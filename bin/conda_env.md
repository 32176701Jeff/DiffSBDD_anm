## install conda
> ```bash
> wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
> bash Miniconda3-latest-Linux-x86_64.sh
> export PATH=/home/jeff/miniconda3/bin:$PATH
> conda init bash
> source ~/.bashrc
> ```

## check cuda version
> ```bash
> nvcc --version
> nvidia-smi
> ```

## conda env
> ```bash
> conda create -n diffsbdd python=3.10 -y
> conda activate diffsbdd
> ```

## torch
> ```bash
> pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
> pip install torchmetrics==0.10.3
> conda install pytorch-lightning=1.7.4 -c conda-forge
> pip install torch-scatter -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
> ```

## other 
> ```bash
> conda install wandb -c conda-forge
> conda install rdkit -c conda-forge
> pip install biopython==1.79
> conda install imageio -c conda-forge
> conda install scipy=1.7.3 -c anaconda
> conda install -c pyg pytorch-scatter
> conda install openbabel -c conda-forge
> conda install seaborn -c conda-forge
> conda install -c conda-forge prody
> conda install -c conda-forge libstdcxx-ng
> conda install rdkit=2022.03.2 -c conda-forge
> ```

### test torch
> ```bash
> python -c "import torch; print(torch.cuda.is_available())"
> python -c "import torch; print(torch.version.cuda)"
> ```