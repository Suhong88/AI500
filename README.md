# AI500 Course Materials

Notebooks and apps for AI500, organized by module (`module_02` to `module_10`, plus `group_project`).
Before each module, run `git pull` to get the latest version, because content may change during the semester.

## Running the notebooks on your own computer (optional)

The course is set up for the HPC server, where everything is already installed. To run the notebooks on your
own computer instead:

1. **Install the tools.** Install [Miniconda](https://www.anaconda.com/download/success) (or Anaconda) and
   [Git](https://git-scm.com/downloads).

2. **Get the course files.** In a terminal (Anaconda Prompt on Windows):

   ```
   git clone https://github.com/Suhong88/AI500
   cd AI500
   ```

3. **Create the course environment** (about 15 to 25 minutes and 8 to 10 GB of disk space):

   ```
   conda env create -f environment.yml
   conda activate AI500Env
   python -m spacy download en_core_web_sm
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
   python -m ipykernel install --user --name ai500env --display-name "AI500Env" --env PYTHONNOUSERSITE 1
   ```

   **Mac users:** before step 3, open `environment.yml` and delete the line
   `--extra-index-url https://download.pytorch.org/whl/cu118` and the `+cu118` endings of the `torch` and
   `torchvision` lines (keep `torch==2.7.1` and `torchvision==0.22.1`). The file is set up for the HPC's
   NVIDIA GPU, and those builds do not exist for Mac.

   **No NVIDIA GPU?** Everything still runs on the CPU. The Module 8 image-model notebook will be very slow.

4. **Add your API key.** Copy `myenv.txt` to a new file named `.env` in this top folder and paste in your own
   OpenAI API key. The other keys are optional. Never share your `.env` file or upload it anywhere; Git is set
   up to ignore it.

5. **Open the notebooks.** Run `jupyter lab` (install it first with `conda install jupyterlab` if needed) and
   choose the **AI500Env** kernel. Some notebooks start with a `%pip install` cell that installs tested
   versions of a few packages: run it once, then restart the kernel.

6. **Optional: local models.** A few optional cells (Module 7 notebook 02B, Module 10 notebook 01, section 9)
   run an open-weight model on your computer with [Ollama](https://ollama.com). Skip them if you do not have
   Ollama.
