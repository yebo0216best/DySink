"""Portable per-node launcher for DySink training and inference."""

import argparse
import ipaddress
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "train": ("train.py", "configs/long_tuning.yaml", "logs/long_tuning"),
    "inference": ("inference.py", "configs/inference.yaml", None),
    "interactive": ("inference.py", "configs/interactive.yaml", None),
}


def env_value(*names, default=None):
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return default


def mlp_value(name):
    value = env_value(name)
    role = env_value("MLP_ROLE")
    if value is not None and role is not None and role.upper() != "WORKER":
        raise ValueError("MLP auto-detection supports WORKER jobs; supply explicit topology for other roles")
    return value


def mlp_hosts():
    value = mlp_value("MLP_WORKER_ALL_HOSTS")
    if value is None:
        return []
    hosts = [host.strip() for host in value.split(",")]
    keys = [host.lower().rstrip(".") for host in hosts]
    if not all(keys) or len(set(keys)) != len(keys):
        raise ValueError("MLP_WORKER_ALL_HOSTS must contain distinct, non-empty hosts in rank order")
    return hosts


def host_identifiers(host):
    """Names and routable addresses identifying a host, excluding loopback."""
    host = host.strip().lower().rstrip(".")
    if not host:
        return set()
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        addresses = {host} if host != "localhost" else set()
        try:
            for result in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP):
                address = ipaddress.ip_address(result[4][0])
                if not address.is_loopback and not address.is_unspecified:
                    addresses.add(str(address))
        except socket.gaierror:
            pass
        return addresses
    return set() if address.is_loopback or address.is_unspecified else {str(address)}


def local_host_identifiers():
    hosts = [socket.gethostname(), socket.getfqdn()]
    hosts += [env_value("MLP_HOST", default=""), env_value("MLP_PRIMARY_HOST", default="")]
    try:
        # All interfaces, not just the first address returned by hostname -I.
        result = subprocess.run(["hostname", "-I"], capture_output=True, text=True,
                                check=True, timeout=5)
        hosts += result.stdout.split()
    except (OSError, subprocess.SubprocessError):
        pass
    identities = set()
    for host in hosts:
        identities.update(host_identifiers(host))
    return identities


def resolve_topology(args):
    """CLI/general environment wins over MLP; only resolve missing fields."""
    hosts = None
    nnodes = args.nnodes
    if nnodes is None:
        count = mlp_value("MLP_WORKER_NUM")
        if count is not None:
            try:
                nnodes = int(count)
            except ValueError as error:
                raise ValueError("MLP_WORKER_NUM must be a positive integer") from error
        else:
            hosts = mlp_hosts()
            nnodes = len(hosts) or 1
    if nnodes < 1:
        raise ValueError("--nnodes must be positive")

    rank, master_addr = args.node_rank, args.master_addr
    if nnodes > 1:
        if rank is None:
            role_index = mlp_value("MLP_ROLE_INDEX")
            if role_index is not None:
                try:
                    rank = int(role_index)
                except ValueError as error:
                    raise ValueError("MLP_ROLE_INDEX must be an integer node rank") from error
        if master_addr is None:
            master_addr = mlp_value("MLP_WORKER_0_HOST")
        if rank is None or not master_addr:
            hosts = mlp_hosts() if hosts is None else hosts
            if hosts:
                if len(hosts) != nnodes:
                    raise ValueError("MLP_WORKER_ALL_HOSTS length must match --nnodes for auto-detection")
                if not master_addr:
                    master_addr = hosts[0]
                if rank is None:
                    local = local_host_identifiers()
                    matches = [i for i, host in enumerate(hosts) if local & host_identifiers(host)]
                    if len(matches) != 1:
                        raise ValueError("Cannot uniquely match this node in MLP_WORKER_ALL_HOSTS; "
                                         "set --node-rank or NODE_RANK explicitly")
                    rank = matches[0]
        if rank is None or not master_addr:
            raise ValueError("Multi-node launch requires --node-rank and --master-addr, "
                             "or their general/MLP environment variables, on every node")
    rank = 0 if rank is None else rank
    if rank < 0 or rank >= nnodes:
        raise ValueError("--node-rank must be between 0 and nnodes-1")
    return nnodes, rank, master_addr


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra_args = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra_args = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(
        description="Run once per node. Detect MLP worker topology, otherwise use one node and visible GPUs.",
        epilog="Use -- before additional Python-entry-point arguments. Relative paths use the repository root.",
    )
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--config", default=os.environ.get("CONFIG"))
    parser.add_argument("--gpus", help="CUDA_VISIBLE_DEVICES override, e.g. 0,2 or GPU UUIDs")
    parser.add_argument("--nproc-per-node", "--multi-gpu", default=env_value("NPROC_PER_NODE"),
                        help="Worker processes per node: auto (visible GPU count) or a positive integer")
    parser.add_argument("--nnodes", type=int, default=env_value("NNODES"))
    parser.add_argument("--node-rank", type=int, default=env_value("NODE_RANK"))
    parser.add_argument("--master-addr", default=env_value("MASTER_ADDR"))
    parser.add_argument("--master-port", "--port", type=int, default=env_value("MASTER_PORT"))
    parser.add_argument("--logdir")
    parser.add_argument("--dry-run", action="store_true", help="Validate resources and print the command without running it")
    return parser.parse_args(argv), extra_args


def launch_environment(args):
    env = os.environ.copy()
    if "LOCAL_RANK" in env:
        raise ValueError("Run this launcher once per node, outside torchrun workers (LOCAL_RANK is already set)")
    # torchrun otherwise honors an inherited PYTHON_EXEC pointing elsewhere.
    env["PYTHON_EXEC"] = sys.executable
    if args.gpus is not None:
        devices = [device.strip() for device in args.gpus.split(",")]
        if not all(devices) or "-1" in devices or len(set(devices)) != len(devices):
            raise ValueError("--gpus must list distinct CUDA device IDs or UUIDs")
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    return env


def detect_gpu_count(env):
    # Query the same Python/CUDA environment as the eventual workers. A fresh
    # interpreter ensures --gpus is applied before PyTorch initializes CUDA.
    result = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
        env=env, text=True, capture_output=True, check=True,
    )
    return int(result.stdout.strip())


def build_launch(args, extra_args, gpu_count):
    """Build an argv list and child environment without launching any workers."""
    env = launch_environment(args)
    if gpu_count < 1:
        raise ValueError("No CUDA GPUs are visible; check the allocation and CUDA_VISIBLE_DEVICES")
    requested_nproc = args.nproc_per_node
    if requested_nproc is None:
        requested_nproc = mlp_value("MLP_WORKER_GPU") or "auto"
    try:
        nproc = gpu_count if requested_nproc == "auto" else int(requested_nproc)
    except ValueError as error:
        raise ValueError("--nproc-per-node must be 'auto' or a positive integer") from error
    if nproc < 1 or nproc > gpu_count:
        raise ValueError(f"Requested {nproc} workers but {gpu_count} CUDA GPUs are visible; "
                         "use --nproc-per-node auto to use the visible allocation")
    nnodes, rank, master_addr = resolve_topology(args)
    if args.master_port is not None and not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be between 1 and 65535")

    script, default_config, default_logdir = MODES[args.mode]
    config = Path(args.config or default_config)
    if not config.is_absolute():
        config = ROOT / config
    if not config.is_file():
        raise ValueError(f"Config not found: {config}")
    training = default_logdir is not None
    if not training and args.logdir is not None:
        raise ValueError("--logdir is a training option")

    command = [sys.executable]
    if training or nproc > 1 or nnodes > 1:
        command += ["-m", "torch.distributed.run", f"--nproc_per_node={nproc}"]
        if nnodes == 1 and master_addr is None and args.master_port is None:
            command += ["--standalone", "--nnodes=1"]
        else:
            command += [
                f"--nnodes={nnodes}", f"--node_rank={rank}",
                f"--master_addr={master_addr or '127.0.0.1'}",
                f"--master_port={args.master_port or 29500}",
            ]
    # Bind the worker GPU before application imports can cache current_device().
    command += [str(ROOT / "scripts/worker.py"), str(ROOT / script),
                "--config", str(config.resolve())]
    if training:
        command += ["--logdir", args.logdir or os.environ.get("LOGDIR") or default_logdir]
    command += extra_args
    return command, env


def main(argv=None):
    args, extra_args = parse_args(argv)
    try:
        gpu_count = detect_gpu_count(launch_environment(args))
        command, env = build_launch(args, extra_args, gpu_count)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"[DySink launcher] {error}", file=sys.stderr)
        return 2
    print(f"[DySink] Working directory: {ROOT}", flush=True)
    print(f"[DySink] Visible GPUs: {gpu_count}; CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '(not restricted)')}", flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    # Replace the launcher so scheduler signals and the job's exit status go
    # directly to torchrun/the worker, without an extra parent process.
    try:
        os.chdir(ROOT)
        os.execvpe(command[0], command, env)
    except OSError as error:
        print(f"[DySink launcher] {error}", file=sys.stderr)
        return 2
    return 0  # Reached only when execvpe is mocked in tests.


if __name__ == "__main__":
    sys.exit(main())
