[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000114-blue)](https://doi.org/10.82901/nemar.nm000114)

# MDD Patients and Healthy Controls EEG Data

## Introduction

This dataset contains resting-state and task-based EEG recordings from patients diagnosed with Major Depressive Disorder (MDD) and healthy control participants (H). The data was collected to investigate differences in brain electrical activity between MDD patients and healthy individuals across different mental states. The dataset includes 64 participants (30 healthy controls and 34 MDD patients) with recordings during eyes-closed rest, eyes-open rest, and an oddball P300 task. Not every participant has all three recordings. This dataset enables research on neurophysiological biomarkers of depression, comparative studies of brain activity patterns between clinical and healthy populations, and investigation of attentional processing differences in MDD.

## Repeated recordings

The 181 recordings have 165 different contents. Some files are identical under different labels: all three recordings of sub-HS27 and sub-HS30, all three of sub-MDDS33 and sub-MDDS34, the P300 recording of sub-HS1, sub-HS2, sub-HS3, sub-HS4, sub-HS7, sub-HS10, sub-HS11, sub-HS12, sub-HS17 and sub-HS29, and the two eyes-open runs of sub-HS15. It is not known which label each of these belongs to. Keep identical files in the same group when you split the data.

## Overview of the experiment

Participants underwent three recording conditions: (1) eyes-closed resting state, (2) eyes-open resting state, and (3) an auditory oddball P300 task. During the resting-state conditions, participants were instructed to sit quietly with either their eyes closed (EC) or eyes open (EO) for the duration of the recording. In the P300 task, participants were presented with auditory stimuli consisting of frequent standard tones (80% probability) and infrequent target tones (20% probability), and were required to mentally count the target tones. Note: Mumtaz et al. (2017) describe the oddball task as visual, with three shapes on a screen, and a band-pass filter from 0.1 to 70 Hz. EEG was recorded using a 19-channel monopolar EEG system with electrodes positioned according to the International 10-20 system, referenced to linked ears (A1+A2). The sampling rate was 256 Hz. Hardware filters included a high-pass filter at 0.5 Hz and a low-pass filter at 70 Hz, with a 50 Hz notch filter to remove power line noise. All electrode impedances were maintained below 5 kΩ. The recordings were conducted in a controlled environment to minimize external artifacts. One participant (MDD S15) had two separate recording sessions, resulting in duplicate recordings for this subject.

## Description of the preprocessing if any

The original EDF files have been converted to BIDS format. Channel names have been standardized by extracting the electrode names from the original "EEG <electrode>-<reference>" format. Channels originally referenced to the left ear (LE) are now labeled with just the electrode name, while other bipolar derivations (e.g., A2-A1, 23A-23R, 24A-24R) retain their bipolar notation in the format "<electrode1>-<electrode2>". The dataset includes 19 standard EEG channels plus three additional bipolar channels. Subject IDs have been prefixed with their diagnostic group ("H" for healthy controls, "MDD" for Major Depressive Disorder patients) to facilitate group comparisons. All recordings were artifact-free segments selected from longer recording sessions, with epochs containing excessive oculographic or myographic artifacts excluded during initial data collection.

## Description of the event values if any

No events.tsv files are provided as the recordings represent continuous resting-state or task conditions without discrete trial markers. The experimental condition for each recording is indicated by the "task" field in the BIDS filename:
- "eyesClosed": eyes-closed resting state
- "eyesOpen": eyes-open resting state  
- "P300": auditory oddball task (continuous recording during the entire task block)

For the P300 task recordings, while individual stimulus onsets are not marked in events.tsv files, the entire recording represents the period during which participants performed the auditory oddball counting task.

## Ethics

Mumtaz et al. (2017, https://doi.org/10.1371/journal.pone.0171409), who name the figshare record 4244171 as their data, state:

> In this research, a sample of 34 MDD outpatients (17 males and 17 females, mean age = 40.3 ±12.9) was recruited according to the experiment design approved by the human ethics committee of the Hospital Universiti Sains Malaysia (HUSM), Kelantan, Malaysia. The study participants were able to sign the consent forms of participation and were briefed about the experiment design.

The paper gives no approval number. It also describes 30 healthy controls.

## Citation

When using this dataset, please cite:

1. Mumtaz, W., Xia, L., Ali, S. S. A., Yasin, M. A. M., Hussain, M., & Malik, A. S. (2017). Electroencephalogram (EEG)-based computer-aided technique to diagnose major depressive disorder (MDD). Biomedical Signal Processing and Control, 31, 108-115. https://doi.org/10.1016/j.bspc.2016.07.006

2. Mumtaz, Wajid (2016). MDD Patients and Healthy Controls EEG Data (New). figshare. Dataset. https://doi.org/10.6084/m9.figshare.4244171.v2

3. Mumtaz, W., Xia, L., Mohd Yasin, M. A., Azhar Ali, S. S., & Malik, A. S. (2017). A wavelet-based technique to predict treatment outcome for Major Depressive Disorder. PLoS ONE, 12(2), e0171409. https://doi.org/10.1371/journal.pone.0171409

**Data curators:**
Pierre Guetschel (BIDS conversion)

Original data collection team:
- Wajid Mumtaz (Universiti Teknologi PETRONAS)
- Likun Xia (Universiti Teknologi PETRONAS)
- Syed Saad Azhar Ali (Universiti Teknologi PETRONAS)
- Mohd Azhar Mohd Yasin (Universiti Teknologi PETRONAS)
- Mazhar Hussain (Universiti Teknologi PETRONAS)
- Aamir Saeed Malik (Universiti Teknologi PETRONAS)


---

## Automatic report

*Report automatically generated by `mne_bids.make_report()`.*

>  The MDD Patients and Healthy Controls EEG Data dataset was created by Wajid
Mumtaz, Likun Xia, Syed Saad Azhar Ali, Mohd Azhar Mohd Yasin, Mazhar Hussain,
and Aamir Saeed Malik and conforms to BIDS version 1.7.0. This report was
generated with MNE-BIDS (https://doi.org/10.21105/joss.01896). The dataset
consists of 64 participants (sex were all unknown; handedness were all unknown;
ages all unknown) . Data was recorded using an EEG system sampled at 256.0 Hz
with line noise at n/a Hz. There were 181 scans in total. Recording durations
ranged from 180.0 to 686.0 seconds (mean = 408.84, std = 155.23), for a total of
74000.29 seconds of data recorded over all scans. For each dataset, there were
on average 21.24 (std = 0.97) recording channels per scan, out of which 21.24
(std = 0.97) were used in analysis (0.0 +/- 0.0 were removed from analysis).