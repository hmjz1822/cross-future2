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
For training the model on Human3.6m using 2D keypoints obtained by CPN, please run:
```bash
python run.py -k cpn_ft_h36m_dbb --train --batch_size 512 --epoch 20
```

For training the model on Human3.6m using ground-truth 2D keypoints, please run:
```bash
python run.py -k gt --train --batch_size 256 --epoch 20
```

## Evaluating our models

You can download our pre-trained models from [Google Drive](https://drive.google.com/drive/folders/1-nd7HRCvks8Q12UqzGBTbt9yZt7LGtMe?usp=drive_link). Put `model_cfi_gt.pth`, `model_cfi_cpn.pth` in the `./checkpoint` directory. Both of the models are trained on Human3.6M dataset.

To evaluate the model trained on Human3.6m using 2D keypoints obtained by CPN, run:
```bash
python run.py -k cpn_ft_h36m_dbb --evaluate --previous_dir checkpoint/model_cfi_cpn.pth
```

To evaluate the model trained on Human3.6m using ground-truth 2D keypoints, run:
```bash
python run.py -k gt --evaluate --previous_dir checkpoint/model_cfi_gt.pth
```

To evaluate the model on the test set of MPI-INF-3DHP, run:
```bash
python run.py --dataset 3dhp -k cpn_ft_h36m_dbb --evaluate --previous_dir checkpoint/model_cfi_cpn.pth
```


# Acknowledgement
Our code refers to the following repositories.
* [VideoPose3D](https://github.com/facebookresearch/VideoPose3D)
* [P-STMO](https://github.com/paTRICK-swk/P-STMO/tree/main)
* [MHFormer](https://github.com/Vegetebird/MHFormer)

We thank the authors for releasing their codes. If you use our code, please consider citing our paper as well.




