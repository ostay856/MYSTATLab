# MYSTATLab

Software for the MYSTAT potentiostat/galvanostat.

## Install with Anaconda

1. Download and install Anaconda (https://www.anaconda.com/download) or
   Miniconda.
2. Download this repository and unzip it (on GitHub: Code > Download ZIP), or
   clone it with git.
3. Open the Anaconda Prompt (Windows: Start menu > Anaconda Prompt) or a
   terminal (macOS, Linux).
4. Go to the repository folder, the one that holds `environment.yml`, for
   example:

   ```
   cd C:\Users\<you>\Downloads\MYSTATLab
   ```

5. Create the environment. This installs Python 3.11 and every package the
   software needs, and takes a few minutes:

   ```
   conda env create -f environment.yml
   ```

6. Activate the environment. Do this each time you open a new Anaconda Prompt:

   ```
   conda activate MYSTATLab
   ```
