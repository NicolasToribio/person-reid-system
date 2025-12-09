# Person Re-Identification System

A real-time person re-identification (Re-ID) system that detects, tracks, and re-identifies individuals across video frames using deep learning. The system maintains persistent identity assignments as people move through the camera's field of view, leave, and return.

## Features

- **Real-time person detection** using MobileNet-SSD
- **Deep feature extraction** using OSNet (Omni-Scale Network) fine-tuned on Market-1501
- **Temporal tracking** with IoU and embedding-based association
- **Re-identification** across camera exits and re-entries
- **Live visualization** with bounding boxes, person IDs, and confidence scores
- **Persistent gallery** that saves and loads known identities

## Performance

- **Rank-1 Accuracy:** 92.2%
- **Mean Average Precision (mAP):** 80.8%
- **Processing Speed:** ~15-20 FPS on NVIDIA RTX 4500

## Project Structure

```
├── FS_live_demo.py        # Main entry point - live camera demo
├── FS_reid_pipeline.py    # Core pipeline: detection, extraction, matching
├── FS_tracking.py         # Temporal tracking module
├── models/
│   ├── detection/         # MobileNet-SSD weights
│   │   ├── MobileNetSSD_deploy.prototxt
│   │   └── MobileNetSSD_deploy.caffemodel
│   └── reid/
│       └── trained/       # Fine-tuned OSNet weights
│           └── model.pth.tar-60
├── data/
│   └── gallery.npz        # Saved person embeddings (auto-generated)
├── src/                   # Module imports directory
├── requirements.txt       # Python dependencies
└── README.md
```

## Requirements

- Python 3.8+
- PyTorch 2.9+
- OpenCV 4.11+
- torchreid 0.2.5
- NumPy, SciPy, scikit-learn
- CUDA-capable GPU (recommended for real-time performance)

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://gitlab.com/chandan_k-group/fall_25/person_reidentification.git
cd person_reidentification
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

**Standard Installation:**
```bash
pip install -r requirements.txt
```

**For CUDA/GPU Support (Recommended):**

If you have an NVIDIA GPU and want GPU acceleration, install PyTorch with CUDA support first, then install the remaining dependencies:

```bash
# Install PyTorch with CUDA 11.8 support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

To verify CUDA is available:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 4. Download Model Weights

**MobileNet-SSD (Detection):**
Place the following files in `models/detection/`:
- `MobileNetSSD_deploy.prototxt`
- `MobileNetSSD_deploy.caffemodel`

These can be downloaded from the OpenCV GitHub repository or BVLC Caffe Model Zoo.

**OSNet (Re-ID):**
The trained model file `model.pth.tar-60` should be placed in `models/reid/trained/`.

### 5. Verify Setup

```bash
python -c "import torch; import cv2; import torchreid; print('Setup OK')"
```

## Usage Instructions

### Running the Live Demo

```bash
python FS_live_demo.py
```

This opens your webcam and begins real-time person re-identification.

### Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `C` | Clear the gallery (reset all person IDs) |
| `S` | Save the current gallery to disk |

### Example Session

1. Run `python FS_live_demo.py`
2. Stand in front of the camera - you'll be assigned "Person_1"
3. Walk out of frame, then return - the system should recognize you as "Person_1"
4. Have another person enter - they'll be assigned "Person_2"
5. Press `S` to save the gallery for future sessions
6. Press `Q` to quit

### Using a Video File Instead of Webcam

Modify line 31 in `FS_live_demo.py`:
```python
cap = cv2.VideoCapture('path/to/your/video.mp4')
```

### Loading a Previously Saved Gallery

The system automatically attempts to load `data/gallery.npz` on startup. To start fresh, either:
- Press `C` during runtime, or
- Delete the `data/gallery.npz` file before running

## Pipeline Architecture

The system implements a 7-stage pipeline:

1. **Video Input** - Capture frames from webcam or video file
2. **Person Detection** - MobileNet-SSD locates people in frame
3. **Feature Extraction** - OSNet generates 512-D embedding vectors
4. **Embedding Storage** - Gallery database stores known identities
5. **Similarity Matching** - Cosine similarity compares embeddings (threshold: 0.83)
6. **Temporal Tracking** - Associates detections across frames using IoU + embeddings
7. **Visualization** - Renders bounding boxes with IDs and confidence scores

## Known Limitations

- **Extreme pose changes:** Accuracy may decrease when subjects turn completely sideways (profile view) compared to their enrolled frontal view
- **Lighting sensitivity:** Performance may degrade in very low light conditions
- **Occlusion:** Partial occlusions can affect detection and re-identification
- **Camera dependency:** Trained on Market-1501 dataset; may need fine-tuning for significantly different camera setups

## Troubleshooting

**"Cannot open camera" error:**
- Try changing the camera index: `cv2.VideoCapture(1)` instead of `cv2.VideoCapture(0)`
- Ensure no other application is using the webcam

**Low FPS:**
- Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Reduce frame resolution in the capture settings

**Person not re-identified after returning:**
- The similarity threshold (0.83) may be too strict for your setup
- Try lowering it in `FS_reid_pipeline.py` line 121

## References

- OSNet: Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification" (ICCV 2019)
- Market-1501: Zheng et al., "Scalable Person Re-identification" (ICCV 2015)
- torchreid: https://github.com/KaiyangZhou/deep-person-reid

## Author

Nick - Deep Learning Computer Vision Course Final Project
