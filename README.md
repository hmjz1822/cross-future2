# A cross-feature interaction network for 3D human pose estimation

This is the official implementation for "A cross-feature interaction network for 3D human pose estimation (Pattern Recognition Letters 2025)" on PyTorch platform.

## Dependencies
Make sure you have the following dependencies installed:
* Ubuntu 20.04
* CUDA 11.2
* Python 3.7.13
* PyTorch 1.8.1
* Matplotlib=3.1.0

## Dataset

Our model is evaluated on [Human3.6M](http://vision.imar.ro/human3.6m) and [MPI-INF-3DHP](https://vcai.mpi-inf.mpg.de/3dhp-dataset/).


### Human3.6M
We set up the Human3.6M dataset in the same way as [VideoPose3D](https://github.com/facebookresearch/VideoPose3D/blob/master/DATASETS.md). 

### MPI-INF-3DHP
We set up the MPI-INF-3DHP dataset in the same way as [P-STMO](https://github.com/paTRICK-swk/P-STMO).

## Training from scratch
### Human 3.6M
For the training stage, please run:
```bash
python run.py --train --model model_cfi --layers 3 --nepoch 20
```









