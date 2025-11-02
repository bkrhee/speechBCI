import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io
import torch
from g2p_en import G2p
import nltk

PHONE_DEF_SIL = [
    'AA', 'AE', 'AH', 'AO', 'AW',
    'AY', 'B',  'CH', 'D', 'DH',
    'EH', 'ER', 'EY', 'F', 'G',
    'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW',
    'OY', 'P', 'R', 'S', 'SH',
    'T', 'TH', 'UH', 'UW', 'V',
    'W', 'Y', 'Z', 'ZH', 'SIL'
]

SIL_DEF = ['SIL']


def _ensure_g2p_resources():
    resources = [
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("corpora/cmudict", "cmudict"),
    ]
    for resource_path, download_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_name, quiet=True)


@lru_cache(maxsize=1)
def _get_g2p():
    _ensure_g2p_resources()
    return G2p()


def makeTorchRecordsFromCompetitionFiles(sessionName, dataPath, torchRecordFolder, splits=None):
    partNames = splits or ['train', 'test', 'competitionHoldOut']

    for partName in partNames:
        sessionPath = f"{dataPath}/{partName}/{sessionName}.mat"
        if not os.path.isfile(sessionPath):
            continue

        dat = scipy.io.loadmat(sessionPath)

        input_features = []
        transcriptions = []
        frame_lens = []
        n_trials = dat['sentenceText'].shape[0]

        for i in range(n_trials):
            features = np.concatenate(
                [dat['tx1'][0, i][:, 0:128], dat['spikePow'][0, i][:, 0:128]],
                axis=1
            )

            sentence_len = features.shape[0]
            sentence = dat['sentenceText'][i].strip()

            input_features.append(features)
            transcriptions.append(sentence)
            frame_lens.append(sentence_len)

        # block-wise feature normalization
        blockNums = np.squeeze(dat['blockIdx'])
        blockList = np.unique(blockNums)
        blocks = []
        for b in range(len(blockList)):
            sentIdx = np.argwhere(blockNums == blockList[b])
            sentIdx = sentIdx[:, 0].astype(np.int32)
            blocks.append(sentIdx)

        for block_indices in blocks:
            feats = np.concatenate(
                input_features[block_indices[0]:(block_indices[-1] + 1)],
                axis=0
            )
            feats_mean = np.mean(feats, axis=0, keepdims=True)
            feats_std = np.std(feats, axis=0, keepdims=True)
            for idx in block_indices:
                input_features[idx] = (input_features[idx] - feats_mean) / (feats_std + 1e-8)

        session_data = {
            'inputFeatures': input_features,
            'transcriptions': transcriptions,
            'frameLens': frame_lens
        }

        folderName = f"{torchRecordFolder}/{partName}"
        convertToTorchRecord(session_data,
                             folderName,
                             np.arange(0, len(input_features)).astype(np.int32))


def convertToTorchRecord(sessionData, recordFolder, partIdx):
    nClasses = 31
    maxSeqLen = 500
    g2p = _get_g2p()

    def _convert_to_ascii(text):
        return [ord(char) for char in text]

    def phoneToId(p):
        return PHONE_DEF_SIL.index(p)

    saveDir = Path(recordFolder)
    saveDir.mkdir(parents=True, exist_ok=True)

    dataset = []
    for trialIdx in partIdx:
        inputFeats = sessionData['inputFeatures'][trialIdx].astype(np.float32)

        classLabels = np.zeros([inputFeats.shape[0], nClasses], dtype=np.float32)
        newClassSignal = np.zeros([inputFeats.shape[0], 1], dtype=np.float32)
        seqClassIDs = np.zeros([maxSeqLen], dtype=np.int32)

        thisTranscription = sessionData['transcriptions'][trialIdx]

        thisTranscription = re.sub(r'[^a-zA-Z\- \']', '', thisTranscription)
        thisTranscription = thisTranscription.replace('--', '').lower()
        phonemes = []
        if len(thisTranscription) == 0:
            phonemes = SIL_DEF
        else:
            for p in g2p(thisTranscription):
                if p == ' ':
                    phonemes.append('SIL')

                p = re.sub(r'[0-9]', '', p)
                if re.match(r'[A-Z]+', p):
                    phonemes.append(p)

            phonemes.append('SIL')

        seqLen = len(phonemes)
        seqClassIDs[0:seqLen] = [phoneToId(p) + 1 for p in phonemes]

        ceMask = np.zeros([inputFeats.shape[0]], dtype=np.float32)
        ceMask[0:sessionData['frameLens'][trialIdx]] = 1

        paddedTranscription = np.zeros([maxSeqLen], dtype=np.int32)
        paddedTranscription[0:len(thisTranscription)] = np.array(_convert_to_ascii(thisTranscription))

        sample = {
            'input_features': torch.from_numpy(inputFeats),
            'class_labels_one_hot': torch.from_numpy(classLabels),
            'new_class_signal': torch.from_numpy(newClassSignal),
            'seq_class_ids': torch.from_numpy(seqClassIDs.astype(np.int64)),
            'n_time_steps': torch.tensor(sessionData['frameLens'][trialIdx], dtype=torch.int64),
            'n_seq_elements': torch.tensor(seqLen, dtype=torch.int64),
            'ce_mask': torch.from_numpy(ceMask),
            'transcription_ascii': torch.from_numpy(paddedTranscription.astype(np.int64)),
            'transcription_text': thisTranscription,
            'phonemes': phonemes
        }

        dataset.append(sample)

    torch.save(dataset, saveDir.joinpath('chunk_0.pt'))
