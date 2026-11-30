# Team 19 (ByteCrew): The Doorbell's Ears

AI255TBD Edge AI · Module 2 · Assignment 2: sensor data acquisition on an ESP32-S3-DevKitC-1 N16R8.
Team: Mayank Bajaj ([@mayank-bajaj-ai24](https://github.com/mayank-bajaj-ai24)), Gajera Kathan Jigneshkumar ([@Kathan1010](https://github.com/Kathan1010)), Aaditya Sharma.

The laptop plays the doorbell's microphone. The 144 team-19 clips are streamed to the board. The board stores the recording (PSRAM, then flash), computes 40 log-mel features as the sound arrives, and sends them back. Every packet and frame is accounted for.

## The submission

| What | Where |
|---|---|
| Single PDF (mission records 1-5, memo, LLM log, team reflection, data card) | [`reports/Team19_Assignment2_Doorbells_Ears.pdf`](reports/Team19_Assignment2_Doorbells_Ears.pdf) (also submitted through the form) |
| Board sketch (finished) | `doorbell_board_starter/doorbell_board_starter.ino`, `doorbell_board_starter/features.h`, `doorbell_board_starter/partitions.csv` |
| Dataset | `team19_dataset.npz` (7,199 frames × 40 log-mels, label, clip_id, first_sample, straddle) |
| Data card | `data_card.md` |
| Commitment memo | `commitment_memo.md` (also in the PDF) |
| Demo run used in the video | `demo_run.py` |
| Demo video (12:10; unplug 7:17, replug 7:24) | [Google Drive](https://drive.google.com/file/d/1Cf4nrnfm_ura8Qx2dMxIy7Fcvwp9sPW3/view?usp=sharing) |

## Our design in one line

16 kHz · anti-alias filter on · int16 · S = 0.75 · COM port at 921,600 baud in real time · PSRAM → SAVE to flash (LittleFS) · 30/20 ms, nfft 512, 40 log-mels on the board in 447 µs per frame · 0 packets lost · board vs laptop 0.004 dB.

## Arduino IDE settings (Tools)

Board **ESP32S3 Dev Module** · USB CDC On Boot **Enabled** · Flash Size **16MB (128Mb)** · PSRAM **OPI PSRAM** · Partition Scheme **Custom** (uses `doorbell_board_starter/partitions.csv`) · everything else default.
Same as an `arduino-cli` board string: `esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=16M,PSRAM=opi,PartitionScheme=custom` (esp32 core 3.3.12).

## Running it

```bash
pip install numpy pyserial matplotlib
# put the course file speech_pool.npz next to team_audio.py (not in this repo: it is the instructor's)
python board_link.py ports
python demo_run.py --port COM9          # the whole demo: info, stream 144 clips, summary, SAVE, unplug, dump+CRC, dataset
```

## Code by mission

| Folder | What it does |
|---|---|
| `mission1/` | `mission1_pipe.py`: bytes/s vs baud, packet size, real-time table, USB speed sweep; `mission1_plots.py` |
| `mission2/` | `quant.py`: quantise/pack/unpack/SQNR; `mission2_signal.py`: aliasing and SQNR; `mission2_storage.py`: SRAM/PSRAM/flash/power-cut test |
| `mission3/` | `features_np.py`: NumPy log-mel/MFCC; `features_starter.h` (the original slow version, for comparison); `host_test.cpp` + `host_compare.py`: board C++ tested on the laptop; `mission3_board.py`, `mission3_plots.py` |
| `mission4/` | `mission4.py`: predict / run / account / speedtest / dataset; `mission4_plots.py` (label shift) |
| `mission5/` | `mission5.py`: board runs for int8 / 8 kHz, laptop-vs-board differences, heat maps, nearest-centroid classifier |

## Results without running anything

Every measurement we made is stored in this repository, so nothing needs to be re-run (and no board is needed) to check our numbers.

| Mission | Stored results | Figures | Key numbers |
|---|---|---|---|
| 1. The pipe | `mission1/results_COM.json`, `results_USB.json` (every run: bytes/s, packets, losses) | `fig1_speed_vs_baud`, `fig2_packet_size`, `fig3_usb_speed_sweep` | COM 11.6 / 92.2 / 192 kB/s at 115,200 / 921,600 / 2,000,000 baud; USB zero loss up to 8x real time |
| 2. What to send, where to keep it | `mission2/signal_results.json` (aliasing, SQNR), `storage_results.json` and `storage_results_before_fix.json` (SRAM, PSRAM, SAVE, power-cut CRC), `sent_payload_crc.npy` | `fig4_aliasing_spectra`, `fig5_sqnr_vs_scale`, `fig6_int8_clipping` | alias at 1,166 Hz; int16 81 dB vs int8 33 dB SQNR; SRAM 229,364 B; CRC 22121e22 after unplugging |
| 3. Features on the board | `mission3/results.json` (starter vs ours: compute time, lag, board vs NumPy, speed sweep, variants) | `fig7_logmel_per_class`, `fig8_compute_time`, `fig9_speed_limit` | 1,860,094 us to 447 us per frame; within 0.0001 dB of NumPy |
| 4. Nothing lost | `mission4/run_full.*`, `run_skip_old.*`, `run_skip_new.*` (`.npz` = every feature frame the board sent, `.json` = counts and accounting), `speedtest.json`, `label_shift.json`, `predictions.json`, `dataset_summary.json` | `fig10_label_shift` | 7,201/7,201 packets, 7,199/7,199 frames, 0 gaps; skip test reports exactly packets 10, 11, 200 |
| 5. Laptop vs board | `mission5/board_*.npz` (board features for 5 settings), `board_*.json`, `results.json` (differences, classifier) | `fig11_difference_heatmaps`, `fig12_classifier` | 0.004 dB mean difference; 72.8% accuracy on laptop and board features |

Scripts that only re-analyse the stored files (no board needed; those marked * also need the course file `speech_pool.npz` next to `team_audio.py`):

```bash
python mission1/mission1_plots.py               # figures 1-3 from the stored results
python mission3/mission3_plots.py               # figures 8-9
python mission4/mission4.py account --tag full  # * loss accounting of the stored full run
python mission4/mission4.py dataset --tag full  # rebuild team19_dataset.npz from the stored board output
python mission4/mission4_plots.py               # figure 10
python mission5/mission5.py analyse             # * laptop vs board, heat maps, classifier
```

`team_audio.py` comes from the course template and is unchanged. We changed `board_link.py` in two small places, each marked "team 19": the SAVE timeout, and `spp=` in the STREAM command.
