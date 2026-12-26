<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="BareInference" width="440">
  </picture>
</p>

<p align="center">Run language models on Apple Silicon, with an engine written in ARM64 assembly and Metal.</p>

```
make -j8
./bare infere model.gguf "What is 2+2?"
```

<p><img src="assets/readme/separator-1.svg" alt="" width="100%"></p>

### Performance

<!-- stats:start -->
<p>
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/stats-narrow.svg">
    <img src="assets/readme/stats.svg" alt="Column chart of the speed of bare and llama.cpp on the CPU and on the GPU, in tokens per second, and of a model of 85.5 GB that bare runs at 0.4 tokens per second, with the figures listed as text below" width="100%">
  </picture>
</p>

Measured on a MacBook Air M3 with 16 GB. A dash means that `bare` writes on the CPU only with this model. Qwen4 is larger than the memory it may use: part of its experts is read from the disk.

The largest model tried is Qwen3 235B-A22B in Q2_K: 85.5 GB of weights on a Mac with 16 GB. `bare` kept 13.6 GB of them in memory and read the others from the disk when they were needed. It is slow, 0.4 tokens per second, but it works: a five-word answer took 54 seconds, loading included. llama.cpp stopped with "Compute error" when it was told to put the whole model on the GPU (`-ngl 99`). Its other settings were not tried with this model.

<details>
<summary>The figures as text, with more models and the time to the first token</summary>

Writing the answer to a one-line question, in tokens per second:

| Model | Format | `bare` CPU | `bare` GPU | llama.cpp CPU | llama.cpp GPU |
|---|---|---:|---:|---:|---:|
| Qwen3.5 4B | Q4_0 | 35.3 | 34.3 | 22.7 | 28.9 |
| MedGemma 2 E4B | Q4_K_XL | 23.2 | 23.3 | 15.1 | 21.7 |
| Qwen4 35B-A3B | IQ2 | 21.8 | – | 10.0 | 20.2 |
| Nemotron Nano 12B v2 | Q4_0 | 13.3 | – | 9.0 | 10.4 |
| Llama 3.2 3B | Q8_0 | 27.9 | 26.3 | – | – |
| gpt-oss 20B | Q4_0 | 25.5 | – | – | – |
| Qwen3.5 9B | B4 | 20.5 | 19.7 | – | – |
| Qwen3.5 9B | BP4 | 19.7 | 19.4 | – | – |
| GLM-4.1V 9B | Q4_K_M | 15.6 | 15.3 | – | – |
| Qwen3.5 9B | Q8_0 | 11.8 | 11.2 | – | – |
| Qwen3 235B-A22B | Q2_K | 0.4 | – | – | – |

CPU and GPU are `--cpu` and `--gpu` for `bare`, `-ngl 0` and the default mode for llama.cpp (`-ngl 99` for MedGemma). Most figures come from one run, the others are the median. gpt-oss varied from 18.8 to 28.6; like Qwen4, it is larger than the memory it may use. A dash means that `bare` writes on the CPU only, or that there is no measurement.

Reading a prompt of about 1,100 tokens with Qwen4: 204 tokens per second with `bare --gpu`, 200 with `--cpu`, 87 with llama.cpp. With `--warmup`, `bare` read it at 197 to 232.

Time to the first token with `bare`, for the same one-line question, in seconds. It is the loading of the model, then the reading of the question (15 to 76 tokens). "First" is the first run of a model, "again" a run right after, while macOS still has the file in memory:

| Model | Format | Loading, first | Loading, again | First token, first | First token, again |
|---|---|---:|---:|---:|---:|
| Qwen3.5 4B | Q4_0 | – | 0.10 | – | 0.25 |
| MedGemma 2 E4B | Q4_K_XL | 1.23 | 0.33 | 1.44 | 0.44 |
| Qwen4 35B-A3B | IQ2 | 1.25 | 0.22 | 2.71 | 1.56 |
| Nemotron Nano 12B v2 | Q4_0 | 2.10 | 0.13 | 2.50 | 0.54 |
| Llama 3.2 3B | Q8_0 | 1.01 | 0.06 | 1.15 | 0.21 |
| gpt-oss 20B | Q4_0 | 0.67 | 0.17 | 3.48 | 2.88 |
| Qwen3.5 9B | B4 | 1.45 | 0.12 | 1.68 | 0.37 |
| Qwen3.5 9B | BP4 | 1.45 | 0.13 | 1.69 | 0.38 |
| GLM-4.1V 9B | Q4_K_M | 1.73 | 0.15 | 1.88 | 0.48 |
| Qwen3.5 9B | Q8_0 | 2.52 | 0.14 | 2.86 | 0.42 |

26 December 2026, `bare` A1, llama.cpp 1.2.0 (build 13368). The two programs were asked nearly the same question, not word for word.

</details>
<!-- stats:end -->

<p><img src="assets/readme/separator-2.svg" alt="" width="100%"></p>

### How it works

BareInference reads the architecture and the weight format from the model file, so there is nothing to configure. The file is mapped in memory and, in most cases, its weights are used where they are, without a copy or a conversion.

The kernels that do the arithmetic are written by hand: NEON and the matrix unit (AMX or SME) on the CPU, Metal on the GPU. By default both work together: they share the prompt, then the GPU writes the answer. `--gpu` and `--cpu` keep the work on one side.

The program links to macOS only, no other library. Llama, Qwen, Gemma, Mistral, Phi and GLM models run on the CPU and the GPU. More than 100 other architectures run on the CPU only (except Qwen4, whose experts are on the GPU while it reads a prompt), and most of those were checked on small random models, not on real files.

<p><img src="assets/readme/separator-3.svg" alt="" width="100%"></p>

### Supported Macs

| Mac | Status | CPU | GPU |
|---|---|---|---|
| M1 | Not supported: the chip has no `i8mm` instructions | | |
| M2 | Should work, not tested yet | NEON, AMX | Metal |
| M3 | Developed and tested on this chip | NEON, AMX | Metal, plus GPU machine code for the BP4 format |
| M4, M5 | Should work, not tested yet | NEON, SME | Metal |

Building needs macOS 15 or later, Xcode with its Metal toolchain, and Python 3. `./bare audit` checks every kernel on your Mac.

<p><img src="assets/readme/separator-4.svg" alt="" width="100%"></p>

### Command line

<p>
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/terminal-narrow.svg">
    <img src="assets/readme/terminal.svg" alt="Terminal with the commands of bare, listed as text below" width="100%">
  </picture>
</p>

<details>
<summary>The commands as text, to copy</summary>

```
bare infere MODEL PROMPT                    # answers one prompt
bare conversational MODEL                   # opens a chat, keeps the model in memory
bare server MODEL                           # HTTP server, compatible with the OpenAI API
bare decide MODEL REQUEST                   # typed questions, answered with probabilities
bare convert MODEL [OUTPUT]                 # makes a .bare file from GGUF, PyTorch or MLX
bare quantiz INPUT.bare [OUTPUT] --FORMAT   # rewrites a .bare file in another format
bare audit [FILE]                           # checks the program on this Mac, or a model file
bare help [COMMAND]                         # lists the options
```

</details>

`infere --stats` also shows the memory and the load of the CPU and the GPU, and `infere --bench` measures the speed without a prompt. `make install` puts `bare` and its shell completions in `~/.local`.

<p><img src="assets/readme/separator-5.svg" alt="" width="100%"></p>

### Smaller models with `quantiz`

A `.bare` file stores the weights in 32×32 tiles aligned on memory pages, which the CPU and the GPU both read in place. `convert` makes one, then `quantiz` rewrites it with fewer bits per weight:

<p>
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/quantiz-narrow.svg">
    <img src="assets/readme/quantiz.svg" alt="Terminal that converts a model, makes it smaller with quantiz, runs it, and compares the size of five formats, listed as text below" width="100%">
  </picture>
</p>

<details>
<summary>The commands and sizes as text, to copy</summary>

```
./bare convert model-Q8_0.gguf             # makes model-Q8_0.bare, same precision
./bare quantiz model-Q8_0.bare --bp4       # makes model-Q8_0-bp4.bare
./bare infere model-Q8_0-bp4.bare "Hello"
```

File sizes for Llama 3.2 3B:

| Format | Bits per weight | Size | Choose it for |
|---|---:|---:|---|
| `--b8` | 8.5 | 3.19 GiB | Reference quality |
| `--b6` | 6.5 | 2.53 GiB | Quality close to 8 bits |
| `--bp4` | 4.5 | 1.87 GiB | Most uses |
| `--vq3` | 3.5 | 1.55 GiB | The best quality at 3.5 bits |
| `--vq2m` | about 3.1 | 1.45 GiB | Tight memory |

</details>

Fewer bits mean a smaller file, less memory and usually more speed, at some cost in quality.

- Start from the most precise file you have. Adding bits later does not bring the lost precision back.
- Only the matrices of the layers change. Embeddings, output matrix and norms are copied as they are.
- An existing file is never overwritten.
- A BP4 file can also run with fewer bits, without a new conversion: add `--bp4 3`, `mix`, `mix2` or `2` to `infere`.
- A GGUF file that already has the size you want runs directly. Converting it at the same number of bits brings about the same speed.

`bare help formats` describes all the formats. The [reference](docs/reference.md) covers the modes, PyTorch and MLX models, the source code and the tests.

<p><img src="assets/readme/separator-6.svg" alt="" width="100%"></p>

### License

The source is public, but this is not open source. You may read it, build it and run it unmodified, for personal and non-commercial use. Everything else needs a written permission: see [LICENSE](LICENSE). Some parts come from other projects and keep their own terms: see [THIRD_PARTY.md](THIRD_PARTY.md).
