# WiCo-PG
M. Sun, L. Bai, Z.Huang, X. Cai, X. Cheng, and J. Wu, “WiCo-PG: Wireless Channel Foundation Model for Pathloss Map Generation via Synesthesia of Machines,” IEEE Transactions on Network Science and Engineering, accepted, 2026. 

<img width="2363" height="820" alt="fig4_v2_00" src="https://github.com/user-attachments/assets/9e3d6f5a-241e-4d39-852b-a869908cc4f0" />



## Dependencies and Installation
- Python 3.9 (Recommend to use [Anaconda](https://www.anaconda.com/))
- Pytorch 2.0.0
- NVIDIA GPU/CPU + CUDA 


## Dataset Preparation
The test datasets used in this paper can be downloaded in the following links [[Dataset]](https://pan.baidu.com/s/1hhRvkblAY081bbqbMp0c_w?pwd=ast5) with the extraction code ast5. 

## Get Started
### Step1: Prepare the Files
- Dataset: Download the dataset and place it under the `dataset/` folder in the root directory.
- Weights: We have released the model weights for inference in [[Model]](https://pan.baidu.com/s/1yCygqjQfikwerCs-mTM2ug?pwd=7a5b) with the extraction code 7a5b. Download them and place it under the `weights/` folder.

### Step2: Run Inference
Once all the required files are in place, you can run the following command:
```
python generate.py
```

## Citation
If you find this repo helpful, please cite our paper.
```
M. Sun, L. Bai, Z.Huang, X. Cai, X. Cheng, and J. Wu, “WiCo-PG: Wireless Channel Foundation Model for Pathloss Map Generation via Synesthesia of Machines,” IEEE Transactions on Network Science and Engineering, accepted, 2026. 
```
