# ORB Feature Extraction Tool

Extract ORB keypoints and descriptors from images with batch processing support.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage
```bash
# Process a directory of images
python extract_orb.py -i ./images/ -o ./output/

# Export features to JSON + NPY files
python extract_orb.py -i ./images/ -o ./output/ --features
```

### Docker
```bash
# Build image
docker build -t orb-extractor:latest .

# Run container
docker run --rm \
  -v $(pwd)/image:/data/input \
  -v $(pwd)/output:/data/output \
  orb-extractor:latest \
  -i /data/input -o /data/output --features
```

## Output Files

| File | Description |
|------|-------------|
| `*.png` | Image with keypoints drawn in red |
| `*.json` | Keypoint data (coordinates, size, angle, response) |
| `*.npy` | ORB descriptor vectors (binary format for matching) |
| `report.json` | Processing summary |

## Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `-i, --input` | Input image path or directory (can be repeated) | Required |
| `-o, --output` | Output directory for processed images | None |
| `-n, --n-features` | Maximum number of ORB features | 500 |
| `--features` | Export features to JSON + NPY files | False |
| `--prefix` | Prefix for output filenames | Directory name |

## Examples

```bash
# Single directory with feature export
python extract_orb.py -i ./images/ -o ./output/ --features

# Multiple directories
python extract_orb.py -i ./cat/ -i ./dog/ -o ./results/ --features

# Custom feature count
python extract_orb.py -i ./images/ -o ./output/ -n 1000 --features

# Custom filename prefix
python extract_orb.py -i ./images/ -o ./output/ --prefix my_images --features
```

## Requirements

- Python 3.8+
- NumPy
- OpenCV (headless)

See `requirements.txt` for specific versions.
