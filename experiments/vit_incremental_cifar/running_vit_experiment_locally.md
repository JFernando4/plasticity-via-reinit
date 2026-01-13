# Instructions on how to run Permuted MNIST experiments in Compute Canada

I use the `mlproject-manager` package to run systematic experiments locally. 
Follow these steps to run the experiments:

1. Export python path and load the virtual environment. Run this command assuming the current directory is `~/swr_paper/`:
```bash
    export PYTHONPATH=.
    source ./venv/bin/activate
```

2. Register the experiment using the following command:
```bash
python -m mlproj_manager.experiments.register_experiment \
--experiment-path ./experiments/vit_incremental_cifar/vit_experiment.py  \
--experiment-class-name IncrementalCIFARExperiment \
--experiment-name full_cifar_dataset 
````
Name your experiment any way you like, but remember that the name has to match the name specified in the config file.

3. Use one of the config files in `./experiments/vit_incremental_cifar/local_config_files/` to run the experiment.
Remember that the experiment name in the config file has to match the name you used in the previous step.
You can run the experiment using the following command:
```bash
    python -m mlproj_manager.main --experiment-name full_cifar_dataset \
    --experiment-config-path ./experiments/vit_incremental_cifar/local_config_files/regular_ln_with_rescaled_wd.json  
```
In the example, I used the config file for the full dataset with regular layer normalization and rescaled weight decay, 
but you can use any of the config files in the folder
