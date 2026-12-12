#!/usr/bin/env python
# Copyright 2017 Calico LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
from __future__ import print_function

from optparse import OptionParser

import gc
import json
import os
import pickle
from queue import Queue
import sys
from threading import Thread

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import tensorflow as tf

if tf.__version__[0] == '1':
  tf.compat.v1.enable_eager_execution()

from basenji import bed
from basenji import dna_io
from basenji import seqnn
from basenji import stream

'''
basenji_satr_bed.py

Perform a multi-mutation in silico saturation mutagenesis of sequences in a
BED file. Each predicted sequence carries several mutations spaced at least
-m nt apart, every alternative allele appears in -r sequences, and per-allele
effects are estimated by linear regression of the summary statistic on the
mutation indicators. Output matches basenji_sat_bed.py.
'''

################################################################################
# main
################################################################################
def main():
  usage = 'usage: %prog [options] <params_file> <model_file> <bed_file>'
  parser = OptionParser(usage)
  parser.add_option('-d', dest='mut_down',
      default=0, type='int',
      help='Nucleotides downstream of center sequence to mutate [Default: %default]')
  parser.add_option('-f', dest='genome_fasta',
      default=None,
      help='Genome FASTA for sequences [Default: %default]')
  parser.add_option('-l', dest='mut_len',
      default=0, type='int',
      help='Length of center sequence to mutate [Default: %default]')
  parser.add_option('-m', dest='mut_distance_min',
      default=64, type='int',
      help='Minimum allowed distance between mutations [Default: %default]')
  parser.add_option('-o', dest='out_dir',
      default='sat_mut', help='Output directory [Default: %default]')
  parser.add_option('-p', dest='processes',
      default=None, type='int',
      help='Number of processes, passed by multi script')
  parser.add_option('-r', dest='mut_reps',
      default=16, type='int',
      help='Number of replicates per mutation [Default: %default]')
  parser.add_option('--rc', dest='rc',
      default=False, action='store_true',
      help='Ensemble forward and reverse complement predictions [Default: %default]')
  parser.add_option('--shifts', dest='shifts',
      default='0',
      help='Ensemble prediction shifts [Default: %default]')
  parser.add_option('--stats', dest='sad_stats',
      default='sum',
      help='Comma-separated list of stats to save: sum, center. [Default: %default]')
  parser.add_option('-t', dest='targets_file',
      default=None, type='str',
      help='File specifying target indexes and labels in table format')
  parser.add_option('-u', dest='mut_up',
      default=0, type='int',
      help='Nucleotides upstream of center sequence to mutate [Default: %default]')
  (options, args) = parser.parse_args()

  if len(args) == 3:
    # single worker
    params_file = args[0]
    model_file = args[1]
    bed_file = args[2]

  elif len(args) == 4:
    # master script
    options_pkl_file = args[0]
    params_file = args[1]
    model_file = args[2]
    bed_file = args[3]

    # load options
    options_pkl = open(options_pkl_file, 'rb')
    options = pickle.load(options_pkl)
    options_pkl.close()

  elif len(args) == 5:
    # multi worker
    options_pkl_file = args[0]
    params_file = args[1]
    model_file = args[2]
    bed_file = args[3]
    worker_index = int(args[4])

    # load options
    options_pkl = open(options_pkl_file, 'rb')
    options = pickle.load(options_pkl)
    options_pkl.close()

    # update output directory
    options.out_dir = '%s/job%d' % (options.out_dir, worker_index)

  else:
    parser.error('Must provide parameter and model files and BED file')

  if not os.path.isdir(options.out_dir):
    os.mkdir(options.out_dir)

  options.shifts = [int(shift) for shift in options.shifts.split(',')]
  options.sad_stats = [sad_stat.lower() for sad_stat in options.sad_stats.split(',')]
  for sad_stat in options.sad_stats:
    if sad_stat not in ['sum', 'center']:
      parser.error('Unrecognized summary statistic "%s"' % sad_stat)

  if options.mut_up > 0 or options.mut_down > 0:
    options.mut_len = options.mut_up + options.mut_down
  else:
    assert(options.mut_len > 0)
    options.mut_up = options.mut_len // 2
    options.mut_down = options.mut_len - options.mut_up

  #################################################################
  # read parameters and targets

  # read model parameters
  with open(params_file) as params_open:
    params = json.load(params_open)
  params_model = params['model']
  params_train = params['train']

  # read targets
  if options.targets_file is None:
    target_slice = None
  else:
    targets_df = pd.read_table(options.targets_file, index_col=0)
    target_slice = targets_df.index

  #################################################################
  # setup model

  seqnn_model = seqnn.SeqNN(params_model)
  seqnn_model.restore(model_file)
  seqnn_model.build_slice(target_slice)
  seqnn_model.build_ensemble(options.rc, options.shifts)

  num_targets = seqnn_model.num_targets()

  #################################################################
  # sequence dataset

  # read sequences from BED
  seqs_dna, seqs_coords = bed.make_bed_seqs(
    bed_file, options.genome_fasta, params_model['seq_length'], stranded=True)

  # filter for worker SNPs
  if options.processes is not None:
    worker_bounds = np.linspace(0, len(seqs_dna), options.processes+1, dtype='int')
    seqs_dna = seqs_dna[worker_bounds[worker_index]:worker_bounds[worker_index+1]]
    seqs_coords = seqs_coords[worker_bounds[worker_index]:worker_bounds[worker_index+1]]

  # 1 hot code
  seqs_1hot = np.array([dna_io.dna_1hot(sd, n_uniform=True) for sd in seqs_dna])
  del seqs_dna
  num_seqs = seqs_1hot.shape[0]

  # determine mutation region limits
  seq_mid = params_model['seq_length'] // 2
  mut_start = seq_mid - options.mut_up
  mut_end = mut_start + options.mut_len

  #################################################################
  # setup output

  scores_h5_file = '%s/scores.h5' % options.out_dir
  if os.path.isfile(scores_h5_file):
    os.remove(scores_h5_file)
  scores_h5 = h5py.File(scores_h5_file, 'w')
  scores_h5.create_dataset('seqs', dtype='bool',
      shape=(num_seqs, options.mut_len, 4))
  for sad_stat in options.sad_stats:
    scores_h5.create_dataset(sad_stat, dtype='float16',
        shape=(num_seqs, options.mut_len, 4, num_targets))

  # store mutagenesis sequence coordinates
  scores_chr = []
  scores_start = []
  scores_end = []
  scores_strand = []
  for seq_chr, seq_start, seq_end, seq_strand in seqs_coords:
    scores_chr.append(seq_chr)
    scores_strand.append(seq_strand)
    if seq_strand == '+':
      score_start = seq_start + mut_start
      score_end = score_start + options.mut_len
    else:
      score_end = seq_end - mut_start
      score_start = score_end - options.mut_len
    scores_start.append(score_start)
    scores_end.append(score_end)

  scores_h5.create_dataset('chr', data=np.array(scores_chr, dtype='S'))
  scores_h5.create_dataset('start', data=np.array(scores_start))
  scores_h5.create_dataset('end', data=np.array(scores_end))
  scores_h5.create_dataset('strand', data=np.array(scores_strand, dtype='S'))

  score_threads = []
  score_queue = Queue()
  for i in range(1):
    sw = ScoreWorker(score_queue, scores_h5, options.sad_stats)
    sw.start()
    score_threads.append(sw)

  #################################################################
  # predict scores, write output

  # find center
  preds_length = seqnn_model.target_lengths[0]
  center_start = preds_length // 2
  if preds_length % 2 == 0:
    center_end = center_start + 2
  else:
    center_end = center_start + 1

  for si in range(num_seqs):
    print('Predicting %d' % si, flush=True)

     # create mutation matrix X_mut3
    X_mut3 = mutation_design_matrix(options.mut_len, options.mut_reps, options.mut_distance_min)
    num_mutseqs = X_mut3.shape[0]

    # make sequence generator
    seqs_gen = satmut_gen(seqs_1hot[si], mut_start, X_mut3)

    # initialize predictions stream
    preds_stream = stream.PredStreamGen(seqnn_model, seqs_gen, params_train['batch_size'])

    # collect sequence predictions
    seq_preds_sum = []
    seq_preds_center = []

    # iterate over predictions and summarize
    for pi in range(num_mutseqs):

      preds_mut = preds_stream[pi]

      # sum
      preds_sum = preds_mut.sum(axis=0)
      seq_preds_sum.append(preds_sum)
      
      # center
      if 'center' in options.sad_stats:
        preds_center = preds_mut[center_start:center_end,:].sum(axis=0)
        seq_preds_center.append(preds_center)

    # finalize into arrays
    seq_preds_sum = np.array(seq_preds_sum)
    seq_preds_center = np.array(seq_preds_center)

    # wait for previous to finish
    score_queue.join()

    # queue sequence for scoring
    seqs_1hot_mut = seqs_1hot[si][mut_start:mut_end]
    seq_pred_stats = (seq_preds_sum, seq_preds_center)
    score_queue.put((seqs_1hot_mut, seq_pred_stats, X_mut3, si))

    gc.collect()

  # finish queue
  print('Waiting for threads to finish.', flush=True)
  score_queue.join()

  # close output HDF5
  scores_h5.close()


def mutation_design_matrix(mut_len, mut_reps, mut_distance_min):
  """Construct a design matrix, in which every nucleotide position
     is changed to its three alternatives in sequences where a minimum
     distance between mutations is assured."""

  # initialize mutation matrix as list
  X_mut3 = []

  # add reference sequence
  X_mut3.append(np.zeros((mut_len, 3), dtype='bool'))
      
  # initial trackers
  msi = 0
  X_mut3_sum = np.zeros((mut_len, 3), dtype='uint')
  X_copos = np.zeros((mut_len,mut_len), dtype='uint')

  # while any mutations need more reps
  while (X_mut3_sum < mut_reps).any():
    X_mut3.append(np.zeros((mut_len, 3), dtype='bool'))

    # initialize this mut sequence's mutations
    mut_seq_pos = []

    # initialize an availability array
    mut_avail = np.ones((mut_len,), dtype='bool')

    # initialize candidates
    mut_candidates = (X_mut3_sum < mut_reps)

    # while any mutations can be added to this sequence
    while mut_candidates.any():

      # select a mutation that needs more reps
      mut_can_pos, mut_can_nt = np.where(mut_candidates)
      mut_next_i = np.random.choice(len(mut_can_pos))
      mut_next_pos, mut_next_nt = mut_can_pos[mut_next_i], mut_can_nt[mut_next_i]
      X_mut3[msi][mut_next_pos,mut_next_nt] = True
      X_mut3_sum[mut_next_pos,mut_next_nt] += 1

      # block out nearby positions
      block_left = max(0, mut_next_pos-mut_distance_min)
      block_right = mut_next_pos+mut_distance_min+1
      mut_avail[block_left:block_right] = False

      # track and block co-occurrences
      X_copos[mut_next_pos,mut_seq_pos] += 1
      X_copos[mut_seq_pos,mut_next_pos] += 1
      mut_seq_pos.append(mut_next_pos)
      mut_avail &= (X_copos[mut_seq_pos].sum(axis=0) == 0)

      # update sums and candidates
      mut_candidates = (X_mut3_sum < mut_reps) & np.expand_dims(mut_avail, axis=-1)

    # update mutation sequence index
    msi += 1

  # remove duplicates? they should all be singletons.

  return np.array(X_mut3, dtype='bool')


def satmut_gen(seq_1hot, mut_start, X_mut3):
  """Construct generator for mutations to the given sequence,
     as defined in the mut_seq X mut_len X 3 matrix."""

  for si in range(X_mut3.shape[0]):
    # copy reference
    seq_mut_1hot = np.copy(seq_1hot)

    # find mutations
    mut_pos, mut_nt = np.where(X_mut3[si])

    for mi in range(len(mut_pos)):
      # update index based on mut_start
      msi = mut_start + mut_pos[mi]

      # determine nucleotide index based on reference
      nts = [0,1,2,3]
      nts_mut = [nts[ni] for ni in range(4) if seq_mut_1hot[msi,ni] != 1]
      ni = nts_mut[mut_nt[mi]]

      # zero and set
      seq_mut_1hot[msi,:] = 0
      seq_mut_1hot[msi,ni] = 1

    yield seq_mut_1hot


class ScoreWorker(Thread):
  """Compute summary statistics and write to HDF."""
  def __init__(self, score_queue, scores_h5, sad_stats):
    Thread.__init__(self)
    self.queue = score_queue
    self.daemon = True
    self.scores_h5 = scores_h5
    self.sad_stats = sad_stats

  def run(self):
    while True:
      try:
        # unload predictions
        seq_1hot_mut, seq_pred_stats, X_mut3, si = self.queue.get()
        seq_preds_sum, seq_preds_center = seq_pred_stats
        num_targets = seq_preds_sum.shape[-1]
        print('Writing %d' % si, flush=True)

        # reshape for regression
        num_mutseqs, mut_len, _ = X_mut3.shape
        X_mut = X_mut3.reshape((num_mutseqs,3*mut_len))

        # write to HDF5
        self.scores_h5['seqs'][si,:,:] = (seq_1hot_mut > 0.5)

        for sad_stat in self.sad_stats:
          # initialize scores
          seq_scores = np.zeros((mut_len, 4, num_targets), dtype='float32')

          # summary stat
          if sad_stat == 'sum':
            seq_preds_stat = seq_preds_sum
          else:
            seq_preds_stat = seq_preds_center

          # regress X_mut to SAD stat
          model = Ridge(alpha=1e-9, fit_intercept=True)
          model.fit(X_mut, seq_preds_stat)

          # for each mutated position
          ci = 0
          for mi in range(mut_len):
            # for each nucleotide
            for ni in range(4):
              if seq_1hot_mut[mi,ni]:
                # reference score
                seq_scores[mi,ni,:] = model.intercept_
              else:
                # mutation score
                seq_scores[mi,ni,:] = model.intercept_ + model.coef_[:,ci]
                ci += 1

          # normalize positions
          seq_scores -= seq_scores.mean(axis=1, keepdims=True)

          # write to HDF5
          self.scores_h5[sad_stat][si,:,:,:] = seq_scores.astype('float16')

      except Exception as e:
        # communicate error
        print('ERROR: Sequence %d failed: %s' % (si, e), file=sys.stderr, flush=True)

      # communicate finished task
      self.queue.task_done()


################################################################################
# __main__
################################################################################
if __name__ == '__main__':
  main()
