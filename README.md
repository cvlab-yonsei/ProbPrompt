# Pytorch implementation of ProbPrompt
This is the implementation of the paper "Learning Probabilistic Prompt for Continual Learning".

For detailed information, please checkout the project site [[website](https://cvlab.yonsei.ac.kr/projects/ProbPrompt/)] or the paper [[arXiv](https://arxiv.org/abs/2607.04711)].



## Requirements
This repository has been tested with the following libraries:
* Python = 3.10.13
* PyTorch = 2.1.2
* torchvision = 0.16.2
* timm = 0.9.12
* scikit-learn = 1.3.2


## Getting started

### Datasets
Datasets should be placed in `data/` under the project root (a symbolic link is also fine, e.g., `ln -s /path/to/dataset data`).
The structure should be organized as follows:

#### CIFAR-100
```bash
└── data
    └── cifar-100-python
        ├── meta
        ├── test
        └── train
```

#### ImageNet-R
```bash
└── data
    └── imagenet-r
        ├── n01443537
        ├── n01484850
        └── ...
```

#### CUB-200
```bash
└── data
    └── CUB_200_2011
        ├── images
        ├── images.txt
        ├── image_class_labels.txt
        └── train_test_split.txt
```

### Pretrained backbone
Download the [ViT-B/16 weights](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k) pretrained on ImageNet-21K and fine-tuned on ImageNet-1K, and place them in `pretrained/`:
```bash
mkdir -p pretrained
wget https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k/resolve/main/pytorch_model.bin -O pretrained/vit_base_patch16_224_augreg2_in21k_ft_in1k.bin
```


### Training
#### CIFAR-100
```bash
sh experiments/cifar-100.sh
```

#### ImageNet-R
```bash
sh experiments/imagenet-r.sh
```

#### CUB-200
```bash
sh experiments/cub-200.sh
```

## Citation
```
@inproceedings{park2026probprompt,
  title={Learning Probabilistic Prompt for Continual Learning},
  author={Park, Hyekang and Lee, Sanghoon and Lee, Geon and Noh, Jongyoun and Ham, Bumsub},
  booktitle={Proceedings of the European Conference on Computer Vision},
  year={2026}
}
```

## References
Our work is mainly built on [CODA-Prompt](https://github.com/GT-RIPL/CODA-Prompt) and [VQ-Prompt](https://github.com/jiaolifengmi/VQ-Prompt). Thanks to the authors!

## License

This project is released under the [GPL-3.0 license](LICENSE).
