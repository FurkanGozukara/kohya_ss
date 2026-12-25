<!-- SECOURSES:START -->
<div align="center">

# Kohya SS GUI Premium: Train FLUX and SDXL LoRA on Your Own Photos

**The Kohya GUI with SECourses features for FLUX and SDXL training: Torch Compile, a dataset preview, an FP8 converter and tested configs for 4 GB to 48 GB GPUs.**

<a href="https://www.patreon.com/posts/110879657"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Kohya FLUX LoRA Training: Full Tutorial &amp; Configs for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/kohya-flux-lora-training-full-tutorial-configs-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=nySGu12Y05k"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Kohya FLUX LoRA Training: Full Tutorial & Configs for Windows & Cloud](https://www.patreon.com/posts/110879657)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [bmaltais/kohya_ss](https://github.com/bmaltais/kohya_ss)

Kohya SS GUI is the web interface by bmaltais for Kohya's training scripts. You load a config, point it at a folder of photos and train a LoRA or a full DreamBooth model of a person, a style or a product.

This is the SECourses fork of it. We added settings for our [sd-scripts-premium](https://github.com/FurkanGozukara/sd-scripts-premium) scripts, a preview that shows how Kohya crops and resizes your images, a FLUX FP8 converter and buttons that open or close all sections at once. The Patreon post has the installers for Windows, RunPod, Massed Compute and SimplePod and the configs for each GPU size.

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=nySGu12Y05k"><img src="https://img.youtube.com/vi/nySGu12Y05k/maxresdefault.jpg" width="100%" alt="Train FLUX on Your Own Photos With Just 8GB VRAM: Kohya GUI LoRA Tutorial (2024, Windows)"></a><br><a href="https://www.youtube.com/watch?v=nySGu12Y05k"><b>Train FLUX on Your Own Photos With Just 8GB VRAM: Kohya GUI LoRA Tutorial (2024, Windows)</b></a><br><a href="https://furkangozukara.com/videos/train-flux-on-your-own-photos-with-just-8gb-vram-kohya-gui-lora/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=FvpWy1x5etM"><img src="https://img.youtube.com/vi/FvpWy1x5etM/maxresdefault.jpg" width="100%" alt="Train FLUX on Your Own Photos With Just a 6 GB GPU: Full Fine-Tuning Course (Kohya, 2024)"></a><br><a href="https://www.youtube.com/watch?v=FvpWy1x5etM"><b>Train FLUX on Your Own Photos With Just a 6 GB GPU: Full Fine-Tuning Course (Kohya, 2024)</b></a><br><a href="https://furkangozukara.com/videos/train-flux-on-your-own-photos-with-just-a-6-gb-gpu-full-fine-tuning/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=RQHmyJVOHXo"><img src="https://img.youtube.com/vi/RQHmyJVOHXo/maxresdefault.jpg" width="100%" alt="FLUX SRPO: The Small Realism Model That Trains on 6GB GPUs, Tested Against FLUX 2 Pro"></a><br><a href="https://www.youtube.com/watch?v=RQHmyJVOHXo"><b>FLUX SRPO: The Small Realism Model That Trains on 6GB GPUs, Tested Against FLUX 2 Pro</b></a><br><a href="https://furkangozukara.com/videos/can-a-flux-model-you-can-train-on-a-6gb-gpu-beat-flux-2-pro-my/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=-uhL2nW7Ddw"><img src="https://img.youtube.com/vi/-uhL2nW7Ddw/maxresdefault.jpg" width="100%" alt="No Powerful GPU? Train a FLUX LoRA in the Cloud in Under 1 Hour (2024 Kohya Guide)"></a><br><a href="https://www.youtube.com/watch?v=-uhL2nW7Ddw"><b>No Powerful GPU? Train a FLUX LoRA in the Cloud in Under 1 Hour (2024 Kohya Guide)</b></a><br><a href="https://furkangozukara.com/videos/no-powerful-gpu-train-a-flux-lora-in-the-cloud-in-under-1-hour-2024/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=Ym9rdfy2VZ0"><img src="https://img.youtube.com/vi/Ym9rdfy2VZ0/maxresdefault.jpg" width="100%" alt="FLUX Model of Yourself on a Cloud GPU: Install Kohya on Massed Compute"></a><br><a href="https://www.youtube.com/watch?v=Ym9rdfy2VZ0"><b>FLUX Model of Yourself on a Cloud GPU: Install Kohya on Massed Compute</b></a><br><a href="https://furkangozukara.com/videos/no-big-gpu-train-your-own-flux-lora-on-a-cloud-gpu-kohya-setup-on/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=adVhm9aI9Gc"><img src="https://img.youtube.com/vi/adVhm9aI9Gc/maxresdefault.jpg" width="100%" alt="Kohya FLUX Training Not Working? Fix the Accelerate Setup in Under a Minute (2024)"></a><br><a href="https://www.youtube.com/watch?v=adVhm9aI9Gc"><b>Kohya FLUX Training Not Working? Fix the Accelerate Setup in Under a Minute (2024)</b></a><br><a href="https://furkangozukara.com/videos/kohya-flux-training-not-working-fix-the-accelerate-setup-in-under-a/">Chapters, notes and transcript</a></td>
</tr>
</table>

<details><summary><b>More related videos (4)</b></summary>

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=EEV8RPohsbw"><img src="https://img.youtube.com/vi/EEV8RPohsbw/maxresdefault.jpg" width="100%" alt="Train SDXL on Yourself: DreamBooth Full Fine-Tuning With Kohya on Windows and RunPod (2023)"></a><br><a href="https://www.youtube.com/watch?v=EEV8RPohsbw"><b>Train SDXL on Yourself: DreamBooth Full Fine-Tuning With Kohya on Windows and RunPod (2023)</b></a><br><a href="https://furkangozukara.com/videos/train-sdxl-on-yourself-dreambooth-full-fine-tuning-with-kohya-on/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=16-b1AjvyBE"><img src="https://img.youtube.com/vi/16-b1AjvyBE/maxresdefault.jpg" width="100%" alt="No Strong GPU? Train SDXL DreamBooth for Free on Kaggle, 30 GPU Hours a Week (2023 Tutorial)"></a><br><a href="https://www.youtube.com/watch?v=16-b1AjvyBE"><b>No Strong GPU? Train SDXL DreamBooth for Free on Kaggle, 30 GPU Hours a Week (2023 Tutorial)</b></a><br><a href="https://furkangozukara.com/videos/no-strong-gpu-train-sdxl-dreambooth-for-free-on-kaggle-30-gpu-hours-a/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=sBFGitIvD2A"><img src="https://img.youtube.com/vi/sBFGitIvD2A/maxresdefault.jpg" width="100%" alt="Train SDXL on Your Own Face With a 12GB GPU: Kohya LoRA Masterclass (2023)"></a><br><a href="https://www.youtube.com/watch?v=sBFGitIvD2A"><b>Train SDXL on Your Own Face With a 12GB GPU: Kohya LoRA Masterclass (2023)</b></a><br><a href="https://furkangozukara.com/videos/train-sdxl-on-your-own-face-with-a-12gb-gpu-kohya-lora-masterclass/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=AY6DMBCIZ3A"><img src="https://img.youtube.com/vi/AY6DMBCIZ3A/maxresdefault.jpg" width="100%" alt="Real or AI? I Trained SDXL on My Own Face With Kohya LoRA (2023 Tutorial)"></a><br><a href="https://www.youtube.com/watch?v=AY6DMBCIZ3A"><b>Real or AI? I Trained SDXL on My Own Face With Kohya LoRA (2023 Tutorial)</b></a><br><a href="https://furkangozukara.com/videos/real-or-ai-i-trained-sdxl-on-my-own-face-with-kohya-lora-2023-tutorial/">Chapters, notes and transcript</a></td>
</tr>
</table>

</details>

## 📖 Guides on furkangozukara.com

- [Kohya FLUX LoRA Training: Full Tutorial & Configs for Windows & Cloud](https://furkangozukara.com/apps/kohya-flux-lora-training-full-tutorial-configs-for-windows-cloud/): Kohya SS GUI FLUX LoRA training step by step, with the best optimized configs for 4 GB to 48 GB GPUs and a 68 minute Windows tutorial with 74 chapters.
- [Kohya FLUX LoRA Training Best Settings and Configs by VRAM](https://furkangozukara.com/guides/kohya-flux-lora-training-settings-vram/): Kohya FLUX LoRA training best settings by VRAM. Pick the ready config for 4 GB to 48 GB GPUs, use FP8 Scaled and block swap, and choose FLUX Dev, Krea or SRPO.
- [Image Captioning for LoRA Training: Qwen3-VL vs JoyCaption](https://furkangozukara.com/guides/image-captioning-for-lora-training/): When a trigger word beat captions in our trainings, a CPU-tested free batch captioner, Qwen3-VL vs JoyCaption captions side by side, and Ideogram 4 JSON.
- [AI Model Training Tutorials: LoRA, DreamBooth & Fine-Tuning (Kohya, OneTrainer)](https://furkangozukara.com/playlists/master-stable-diffusion-dreambooth/): Train AI image and video models on your own photos: LoRA training, DreamBooth and full fine-tuning for Stable Diffusion, SDXL, FLUX, Qwen Image, Wan and more.
- [LoRA Training & AI Model Fine Tuning 2027: Train Your Own AI](https://furkangozukara.com/courses/lora-training-and-ai-model-fine-tuning-2027-train-your-own-ai/): Fine-tune FLUX, Qwen Image, Wan 2.2, SDXL, Z-Image, LTX, Krea 2: LoRA & DoRA for AI image generation and video.

## 🧩 Related SECourses apps and posts

- **[Kohya FLUX Fine Tuning / DreamBooth Training Tutorial: Windows & Cloud](https://www.patreon.com/posts/112099700)**: Kohya FLUX full fine tuning / DreamBooth trains full checkpoints with configs for GPUs with as low as 8 GB VRAM, all using Torch Compile on Windows and Linux. ([guide](https://furkangozukara.com/apps/kohya-flux-fine-tuning-dreambooth-training-tutorial-windows-cloud/))
- **[Kohya GUI Kaggle Notebook: Free SD 1.5 & SDXL Training on Dual T4 GPUs](https://www.patreon.com/posts/88397937)**: Kohya GUI Kaggle notebook trains Stable Diffusion 1.5 and SDXL LoRA or DreamBooth models for free on a Kaggle account, on a single T4 or dual T4 GPUs. ([guide](https://furkangozukara.com/apps/kohya-gui-kaggle-notebook-free-sd-1-5-sdxl-training-on-dual-t4-gpus/))
- **[Musubi Tuner App: 1-Click LoRA & Fine-Tune Training With 435 Presets](https://www.patreon.com/posts/137551634)**: SECourses Musubi Tuner trains LoRAs and full fine-tunes of Qwen Image, Wan 2.2, FLUX 2, Z Image and LTX 2.3 on Windows or cloud GPUs with 435 ready presets. ([guide](https://furkangozukara.com/apps/musubi-tuner-app-1-click-lora-fine-tune-training-with-435-presets/))
- **[Kohya FLUX LoRA Training Experiments: All 104 Trainings Listed](https://www.patreon.com/posts/110838414)**: FLUX LoRA training experiments run with Kohya on an 8x RTX A6000 RunPod machine, 3000 steps each, with every trained model listed and shared on Hugging Face. ([guide](https://furkangozukara.com/apps/kohya-flux-lora-training-experiments-all-104-trainings-listed/))

## ❓ Questions and answers

**Where do I get the Kohya SS GUI 1-click installer and FLUX configs?**

In the [Kohya FLUX LoRA Training post on Patreon](https://www.patreon.com/posts/110879657). One zip holds the installers, the LoRA configs and the DreamBooth configs.

**What GPU do I need to train a FLUX LoRA with Kohya?**

The post has configs from 4 GB to 48 GB. A card with more VRAM trains faster, and the [Windows tutorial](https://www.youtube.com/watch?v=nySGu12Y05k) shows how to choose the right file.

**Can I train without my own GPU?**

Yes. Rent one on RunPod, Massed Compute or SimplePod with the scripts from the post, or use the [free Kaggle notebook](https://www.patreon.com/posts/88397937) for SD 1.5 and SDXL.

**Do FLUX LoRA trainings need regularization images?**

In our tests FLUX got no benefit from them. For SDXL we recommend them, with one repeat.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

## Original project README

<!-- SECOURSES:END -->

# Kohya's GUI

[![GitHub stars](https://img.shields.io/github/stars/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/network/members)
[![License](https://img.shields.io/github/license/bmaltais/kohya_ss)](LICENSE.md)
[![GitHub issues](https://img.shields.io/github/issues/bmaltais/kohya_ss)](https://github.com/bmaltais/kohya_ss/issues)

This is a GUI and CLI for training diffusion models.

This project provides a user-friendly Gradio-based Graphical User Interface (GUI) for [Kohya's Stable Diffusion training scripts](https://github.com/kohya-ss/sd-scripts). 
Stable Diffusion training empowers users to customize image generation models by fine-tuning existing models, creating unique artistic styles, 
and training specialized models like LoRA (Low-Rank Adaptation).

Key features of this GUI include:
*   Easy-to-use interface for setting a wide range of training parameters.
*   Automatic generation of the command-line interface (CLI) commands required to run the training scripts.
*   Support for various training methods, including LoRA, Dreambooth, fine-tuning, and SDXL training.

Support for Linux and macOS is also available. While Linux support is actively maintained through community contributions, macOS compatibility may vary.

## Table of Contents

- [Installation Options](#installation-options)
  - [Local Installation Overview](#local-installation-overview)
    - [`uv` vs `pip` – What's the Difference?](#uv-vs-pip--whats-the-difference)
  - [Cloud Installation Overview](#cloud-installation-overview)
    - [Colab](#-colab)
    - [Runpod, Novita, Docker](#runpod-novita-docker)
- [Custom Path Defaults](#custom-path-defaults)
    - [LoRA](#lora)
  - [Sample image generation during training](#sample-image-generation-during-training)
  - [Troubleshooting](#troubleshooting)
  - [Page File Limit](#page-file-limit)
  - [No module called tkinter](#no-module-called-tkinter)
  - [LORA Training on TESLA V100 - GPU Utilization Issue](#lora-training-on-tesla-v100---gpu-utilization-issue)
- [SDXL training](#sdxl-training)
- [Masked loss](#masked-loss)
- [Guides](#guides)
  - [Using Accelerate Lora Tab to Select GPU ID](#using-accelerate-lora-tab-to-select-gpu-id)
    - [Starting Accelerate in GUI](#starting-accelerate-in-gui)
    - [Running Multiple Instances (linux)](#running-multiple-instances-linux)
    - [Monitoring Processes](#monitoring-processes)
- [Interesting Forks](#interesting-forks)
- [Contributing](#contributing)
- [License](#license)
- [Change History](#change-history)
  - [v25.0.3](#v2503)
  - [v25.0.2](#v2502)
  - [v25.0.1](#v2501)
  - [v25.0.0](#v2500)


## Installation Options

You can run `kohya_ss` either **locally on your machine** or via **cloud-based solutions** like Colab or Runpod.

- If you have a GPU-equipped PC and want full control: install it locally using `uv` or `pip`.
- If your system doesn’t meet requirements or you prefer a browser-based setup: use Colab or a paid GPU provider like Runpod or Novita.
- If you are a developer or DevOps user, Docker is also supported.

---

### Local Installation Overview

You can install `kohya_ss` locally using either the `uv` or `pip` method. Choose one depending on your platform and preferences:

| Platform     | Recommended Method | Instructions                                |
|--------------|----------------|---------------------------------------------|
| Linux        | `uv`           | [uv_linux.md](./docs/Installation/uv_linux.md) |
| Linux or Mac | `pip`              | [pip_linux.md](./docs/Installation/pip_linux.md)               |
| Windows      | `uv`           | [uv_windows.md](./docs/Installation/uv_windows.md)             |
| Windows      | `pip`          | [pip_windows.md](./docs/Installation/pip_windows.md)           |

#### `uv` vs `pip` – What's the Difference?

- `uv` is faster and isolates dependencies more cleanly, ideal if you want minimal setup hassle.
- `pip` is more traditional, easier to debug if issues arise, and works better with some IDEs or Python tooling.
- If unsure: try `uv`. If it doesn't work for you, fall back to `pip`.

### Cloud Installation Overview

#### 🦒 Colab

For browser-based training without local setup, use this Colab notebook:  
<https://github.com/camenduru/kohya_ss-colab>

- No installation required
- Free to use (GPU availability may vary)
- Maintained by **camenduru**, not the original author

| Colab                                                                                                                                                                          | Info               |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------ |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/camenduru/kohya_ss-colab/blob/main/kohya_ss_colab.ipynb) | kohya_ss_gui_colab |

> 💡 If you encounter issues, please report them on camenduru’s repo.

**Special thanks**  
I would like to express my gratitude to camenduru for their valuable contribution.

#### Runpod, Novita, Docker

These options are for users running training on hosted GPU infrastructure or containers.

- **[Runpod setup](docs/runpod_setup.md)** – Ready-made GPU background training via templates.
- **[Novita setup](docs/novita_setup.md)** – Similar to Runpod, but integrated into the Novita UI.
- **[Docker setup](docs/docker.md)** – For developers/sysadmins using containerized environments.


## Custom Path Defaults with `config.toml`

The GUI supports a configuration file named `config.toml` that allows you to set default paths for many of the input fields. This is useful for avoiding repetitive manual selection of directories every time you start the GUI.

**Purpose of `config.toml`:**

*   Pre-fill default directory paths for pretrained models, datasets, output folders, LoRA models, etc.
*   Streamline your workflow by having the GUI remember your preferred locations.

**How to Use and Customize:**

1.  **Create your configuration file:**
    *   In the root directory of the `kohya_ss` repository, you'll find a file named `config example.toml`.
    *   Copy this file and rename the copy to `config.toml`. This `config.toml` file will be automatically loaded when the GUI starts.
2.  **Edit `config.toml`:**
    *   Open `config.toml` with a text editor.
    *   The file uses TOML (Tom's Obvious, Minimal Language) format, which consists of `key = "value"` pairs.
    *   Modify the paths for the keys according to your local directory structure.
    *   **Important:**
        *   Use absolute paths (e.g., `C:/Users/YourName/StableDiffusion/Models` or `/home/yourname/sd-models`).
        *   Alternatively, you can use paths relative to the `kohya_ss` root directory.
        *   Ensure you use forward slashes (`/`) for paths, even on Windows, as this is generally more compatible with TOML and Python.
        *   Make sure the specified directories exist on your system.

**Structure of `config.toml`:**

The `config.toml` file can have several sections, typically corresponding to different training modes or general settings. Common keys you might want to set include:

*   `model_dir`: Default directory for loading base Stable Diffusion models.
*   `lora_model_dir`: Default directory for saving and loading LoRA models.
*   `output_dir`: Default base directory for training outputs (images, logs, model checkpoints).
*   `dataset_dir`: A general default if you store all your datasets in one place.
*   Specific input paths for different training tabs like Dreambooth, Finetune, LoRA, etc. (e.g., `db_model_dir`, `ft_source_model_name_or_path`).

**Example Configurations:**

Here's an example snippet of what your `config.toml` might look like:

```toml
# General settings
model_dir = "C:/ai_stuff/stable-diffusion-webui/models/Stable-diffusion"
lora_model_dir = "C:/ai_stuff/stable-diffusion-webui/models/Lora"
vae_dir = "C:/ai_stuff/stable-diffusion-webui/models/VAE"
output_dir = "C:/ai_stuff/kohya_ss_outputs"
logging_dir = "C:/ai_stuff/kohya_ss_outputs/logs"

# Dreambooth specific paths
db_model_dir = "C:/ai_stuff/stable-diffusion-webui/models/Stable-diffusion"
db_reg_image_dir = "C:/ai_stuff/datasets/dreambooth_regularization_images"
# Add other db_... paths as needed

# Finetune specific paths
ft_model_dir = "C:/ai_stuff/stable-diffusion-webui/models/Stable-diffusion"
# Add other ft_... paths as needed

# LoRA / LoCon specific paths
lc_model_dir = "C:/ai_stuff/stable-diffusion-webui/models/Stable-diffusion" # Base model for LoRA training
lc_output_dir = "C:/ai_stuff/kohya_ss_outputs/lora"
lc_dataset_dir = "C:/ai_stuff/datasets/my_lora_project"
# Add other lc_... paths as needed

# You can find a comprehensive list of all available keys in the `config example.toml` file.
# Refer to it to customize paths for all supported options in the GUI.
```

**Using a Custom Config File Path:**

If you prefer to name your configuration file differently or store it in another location, you can specify its path using the `--config` command-line argument when launching the GUI:

*   On Windows: `gui.bat --config D:/my_configs/kohya_settings.toml`
*   On Linux/macOS: `./gui.sh --config /home/user/my_configs/kohya_settings.toml`

By effectively using `config.toml`, you can significantly speed up your training setup process. Always refer to the `config example.toml` for the most up-to-date list of configurable paths.

## LoRA

To train a LoRA, you can currently use the `train_network.py` code. You can create a LoRA network by using the all-in-one GUI.

Once you have created the LoRA network, you can generate images using auto1111 by installing [this extension](https://github.com/kohya-ss/sd-webui-additional-networks).

For more detailed information on LoRA training options and advanced configurations, please refer to our LoRA documentation:
- [LoRA Training Guide](docs/LoRA/top_level.md)
- [LoRA Training Options](docs/LoRA/options.md)

## Sample image generation during training

A prompt file might look like this, for example:

```txt
# prompt 1
masterpiece, best quality, (1girl), in white shirts, upper body, looking at viewer, simple background --n low quality, worst quality, bad anatomy, bad composition, poor, low effort --w 768 --h 768 --d 1 --l 7.5 --s 28

# prompt 2
masterpiece, best quality, 1boy, in business suit, standing at street, looking back --n (low quality, worst quality), bad anatomy, bad composition, poor, low effort --w 576 --h 832 --d 2 --l 5.5 --s 40
```

Lines beginning with `#` are comments. You can specify options for the generated image with options like `--n` after the prompt. The following options can be used:

- `--n`: Negative prompt up to the next option.
- `--w`: Specifies the width of the generated image.
- `--h`: Specifies the height of the generated image.
- `--d`: Specifies the seed of the generated image.
- `--l`: Specifies the CFG scale of the generated image.
- `--s`: Specifies the number of steps in the generation.

The prompt weighting such as `( )` and `[ ]` is working.

## Troubleshooting

If you encounter any issues, refer to the troubleshooting steps below.

### Page File Limit

If you encounter an X error related to the page file, you may need to increase the page file size limit in Windows.

### No module called tkinter

If you encounter an error indicating that the module `tkinter` is not found, try reinstalling Python 3.10 on your system.

### LORA Training on TESLA V100 - GPU Utilization Issue

See [Troubleshooting LORA Training on TESLA V100](docs/troubleshooting_tesla_v100.md) for details.

## SDXL training

For detailed guidance on SDXL training, please refer to the [official sd-scripts documentation](https://github.com/kohya-ss/sd-scripts/blob/main/README.md#sdxl-training) and relevant sections in our [LoRA Training Guide](docs/LoRA/top_level.md).

## Masked loss

The masked loss is supported in each training script. To enable the masked loss, specify the `--masked_loss` option.

> [!WARNING]
> The feature is not fully tested, so there may be bugs. If you find any issues, please open an Issue.

ControlNet dataset is used to specify the mask. The mask images should be the RGB images. The pixel value 255 in R channel is treated as the mask (the loss is calculated only for the pixels with the mask), and 0 is treated as the non-mask. The pixel values 0-255 are converted to 0-1 (i.e., the pixel value 128 is treated as the half weight of the loss). See details for the dataset specification in the [LLLite documentation](./docs/train_lllite_README.md#preparing-the-dataset).

## Guides

The following are guides extracted from issues discussions

### Using Accelerate Lora Tab to Select GPU ID

#### Starting Accelerate in GUI

- Open the kohya GUI on your desired port.
- Open the `Accelerate launch` tab
- Ensure the Multi-GPU checkbox is unchecked.
- Set GPU IDs to the desired GPU (like 1).

#### Running Multiple Instances (linux)

- For tracking multiple processes, use separate kohya GUI instances on different ports (e.g., 7860, 7861).
- Start instances using `nohup ./gui.sh --listen 0.0.0.0 --server_port <port> --headless > log.log 2>&1 &`.

#### Monitoring Processes

- Open each GUI in a separate browser tab.
- For terminal access, use SSH and tools like `tmux` or `screen`.

For more details, visit the [GitHub issue](https://github.com/bmaltais/kohya_ss/issues/2577).

## Interesting Forks

To finetune HunyuanDiT models or create LoRAs, visit this [fork](https://github.com/Tencent/HunyuanDiT/tree/main/kohya_ss-hydit)

## Contributing

Contributions are welcome! If you'd like to contribute to this project, please consider the following:
- For bug reports or feature requests, please open an issue on the [GitHub Issues page](https://github.com/bmaltais/kohya_ss/issues).
- If you'd like to submit code changes, please open a pull request. Ensure your changes are well-tested and follow the existing code style.
- For security-related concerns, please refer to our `SECURITY.md` file.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE.md](LICENSE.md) file for details.

## Change History

### v25.0.3

- Upgrade Gradio, diffusers and huggingface-hub to latest release to fix issue with ASGI.
- Add a new method to setup and run the GUI. You will find two new script for both Windows (gui-uv.bat) and Linux (gui-uv.sh). With those scripts there is no need to run setup.bat or setup.sh anymore.

### v25.0.2

- Force gradio to 5.14.0 or greater so it is updated.

### v25.0.1

- Fix issue with requirements version causing huggingface download issues

### v25.0.0

- Major update: Introduced support for flux.1 and sd3, moving the GUI to align with more recent script functionalities.
- Users preferring the pre-flux.1/sd3 version can check out tag `v24.1.7`.
  ```shell
  git checkout v24.1.7
  ```
- For details on new flux.1 and sd3 parameters, refer to the [sd-scripts README](https://github.com/kohya-ss/sd-scripts/blob/sd3/README.md).
