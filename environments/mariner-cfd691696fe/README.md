# Mariner 的 MOOSE 求解环境（Linux x86-64）

本快照配套 [moose-fiberis 的 latest 源码](https://github.com/shenyaojin/moose-fiberis/tree/fe89ee8b0335a1bee4d20129f6a3a79823aeb1e5)。本机原始提交是 `cfd691696fe8b4208bd1879ca6c01ee7970e2d89`，两者的 Git 源码树均为 `212fc9dadca3e616711f90cb84634b0597d047ab`。包中的 PETSc、libMesh 和 MOOSE 可执行文件的验证基线均为 CPU。GPU 服务器可以先在 CPU 上复现这个基线。

## 在新服务器上离线安装

目标机器需有 Linux x86-64、Conda（例如 Miniforge）和可运行脚本的 Python 3。下载 [Release](https://github.com/shenyaojin/fibeRIS/releases/tag/mariner-moose-cpu-cfd691696fe) 中的 tar 和同页的 `SHA256SUMS`，放在同一目录。安装目录应当是新路径。

```sh
sha256sum -c SHA256SUMS
mkdir mariner-moose-cpu-archive
tar -xf mariner-moose-cpu-linux-64.tar -C mariner-moose-cpu-archive
python3 mariner-moose-cpu-archive/install_offline.py "$HOME/moose-envs/mariner-cpu"
conda activate "$HOME/moose-envs/mariner-cpu"
```

安装器校验全部 373 个包并使用本地文件安装。也可以在有网络时，从本目录用 `conda create -n mariner-moose-cpu --file solver-linux-64.explicit.txt` 安装同样的版本和构建。两种方式均需另取 MOOSE 源码，并在目标服务器编译。获取本次源码可以用下面的命令。

```sh
git clone --branch latest --single-branch https://github.com/shenyaojin/moose-fiberis.git
git -C moose-fiberis rev-parse 'HEAD^{tree}'
```

## 版本、来源和验证范围

| 组件 | 已验证的求解环境 |
| --- | --- |
| MOOSE 开发包 | `moose-dev 2026.03.19 mpich` |
| PETSc | `moose-petsc 3.24.5 mpich_0` |
| libMesh | `moose-libmesh 2026.03.17_3463d95 mpich_0` |
| MPICH | `4.3.2` |
| Python / NumPy / SciPy | `3.14.0 / 2.4.2 / 1.17.0` |

实验室原先的 [fibeRIS 环境文件](https://github.com/shenyaojin/fibeRIS/blob/5fb0df3c961bc40b31d87df70565670377aa684c/environment.yml) 在[这次提交](https://github.com/shenyaojin/fibeRIS/commit/175e8161c499518666ffe095b5c3fae0412b4c38)中移除了 `moose-dev==2025.05.13=mpich`。MOOSE 源码中另有 [fiberis-environment.yml](https://github.com/shenyaojin/moose-fiberis/blob/fe89ee8b0335a1bee4d20129f6a3a79823aeb1e5/fiberis-environment.yml)。后者记录的是 Python 3.12.10、PETSc 3.24.3，与原机实际加载的二进制版本有出入。原环境同一包名有多条安装记录，`conda list --explicit` 的结果仍与早期保存的 572 项清单完全相同。

本目录在原机缓存的包中重新解算了一套一致的 CPU 求解依赖，用原始包校验值锁定。测试在干净目录离线安装，屏蔽原 Conda 路径，使用新环境的 PETSc、libMesh、MPICH 和 WASP 运行已有 `combined-opt`。定制的 `ConstantJacobianProblem` 线弹性算例以两个 MPI 进程完成一个时间步。数值比较见 [validation.json](validation.json)。测试范围限于现有可执行文件和该算例。完整源代码重编、GPU 后端和 fibeRIS 的 Python 后处理需另外验证。原机环境的完整文件备份另存于实验室本地。

如需重新打包，在此目录运行 `python3 build_archive.py mariner-moose-cpu-linux-64.tar`。归档保留上游原始的 Conda 包和其中的许可证。每个包的来源、构建号和 SHA-256 可在清单中查到。
