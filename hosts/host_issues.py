"""What went wrong on a host, in words its owner can act on.

Every surface that tells a host about a problem reads it from here: the host
panel on the dashboard, the bell and web push, the email, the worker's own
journal line, the installer's closing message, Xcel AI and the public
troubleshooting page. Each answers the same four questions — what happened,
why, how to fix it, and how to start again — so a host never gets a different
story from two places.

An issue is a ``code``; the copy is in English and French. The facts that make
it specific (the measured speed, the time a hold ends) are passed in, never
written into the copy, so the copy stays the one source.

``who`` says whose move it is:

- ``you``: the host fixes it, on the machine (``fix_on="machine"``) or here on
  the site (``fix_on="site"``, a button or Xcel AI can do it);
- ``wait``: nothing is broken; it clears by itself or by checking again;
- ``renter``: the renter's work caused it, nothing on the host to fix;
- ``us``: Xcelsior has to look at it; the host contacts support.

``action`` is the one button that starts again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

#: The public help page; it has one section per issue, read from this catalog
#: (``GET /api/help/host-issues``), with the heading id :func:`anchor` gives.
DOCS_URL = "https://xcelsior.ca/faq"
SUPPORT_EMAIL = "support@xcelsior.ca"
LANGS = ("en", "fr")

WHO = ("you", "wait", "renter", "us")
FIX_ON = ("machine", "site", "nowhere")
ACTIONS = (
    "check_again",
    "confirm_fixed",
    "update_agent",
    "resume",
    "restart_agent",
    "rerun_install",
    "contact_support",
    "none",
)
SEVERITIES = ("blocking", "warning", "info")

#: The commands a host runs, the same in every language.
UPDATE_COMMAND = "curl -fsSL https://xcelsior.ca/install.sh | bash -s -- --update"
INSTALL_COMMAND = "curl -fsSL https://xcelsior.ca/install.sh | bash"
RESTART_COMMAND = "sudo systemctl restart xcelsior-worker"
STATUS_COMMAND = "systemctl status xcelsior-worker --no-pager"
#: The worker runs as its own system user; reading its journal needs sudo on
#: a machine where the host is not in the adm or systemd-journal group.
JOURNAL_COMMAND = "sudo journalctl -u xcelsior-worker -n 100 --no-pager"
#: The NVIDIA driver version the kernel has loaded (nvidia-smi shows the installed one).
DRIVER_VERSION_COMMAND = "cat /proc/driver/nvidia/version"
#: What the GPU is doing now, and the driver's last errors (Xid lines).
XID_COMMANDS = ("nvidia-smi", "sudo dmesg | grep -iE 'NVRM|Xid' | tail -n 20")
#: Stops a machine from sleeping or suspending, idle or with a laptop's lid closed.
SLEEP_OFF_COMMAND = (
    "sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target"
)
#: What uses Docker's disk, and the images no container uses that are a month old.
DISK_USE_COMMAND = "sudo docker system df"
DISK_PRUNE_COMMAND = "sudo docker image prune -a --filter until=720h"
#: What is using each GPU (compute programs; plain nvidia-smi also lists the desktop).
GPU_PROCESSES_COMMAND = (
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv"
)


@dataclass(frozen=True)
class IssueKind:
    code: str
    who: str
    fix_on: str
    action: str
    severity: str
    #: The verification check (a shield layer) this issue belongs to, if any.
    layer: str | None = None
    commands: tuple[str, ...] = ()


def _kind(code: str, who: str, fix_on: str, action: str, severity: str, **kw: Any) -> IssueKind:
    return IssueKind(code, who, fix_on, action, severity, **kw)


#: The verification checks in shield order, outermost first: what was sold
#: (identity), what it runs on (driver, bus, cooling, network, memory), and
#: what keeps a renter's container in (security). Their names are the check
#: names in hosts/verification.py; a test keeps the two in step.
LAYERS: tuple[str, ...] = (
    "gpu_identity",
    "cuda_readiness",
    "pcie_bandwidth",
    "thermal_stability",
    "network_quality",
    "allocatable_vram",
    "security_posture",
)

KINDS: dict[str, IssueKind] = {
    k.code: k
    for k in (
        # ── A verification check failed ──
        _kind("gpu_identity", "you", "site", "check_again", "blocking", layer="gpu_identity"),
        _kind(
            "cuda_readiness",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="cuda_readiness",
            commands=("nvidia-smi --query-gpu=name,compute_cap --format=csv",),
        ),
        _kind(
            "pcie_bandwidth",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="pcie_bandwidth",
            commands=(
                "nvidia-smi --query-gpu=index,name,pcie.link.gen.current,pcie.link.gen.max,"
                "pcie.link.width.current,pcie.link.width.max --format=csv",
            ),
        ),
        _kind(
            "thermal_stability",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="thermal_stability",
            commands=("nvidia-smi -q -d TEMPERATURE,PERFORMANCE",),
        ),
        _kind(
            "network_quality",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="network_quality",
        ),
        # The network test got no reading, and the reason is not the connection.
        _kind(
            "network_ping_missing",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="network_quality",
            commands=("sudo apt-get install -y iputils-ping",),
        ),
        _kind(
            "network_ping_blocked",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="network_quality",
            commands=("ping -c 5 xcelsior.ca",),
        ),
        _kind(
            "network_download_refused",
            "wait",
            "site",
            "check_again",
            "blocking",
            layer="network_quality",
        ),
        _kind(
            "allocatable_vram",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="allocatable_vram",
            commands=("nvidia-smi", GPU_PROCESSES_COMMAND),
        ),
        _kind(
            "security_posture",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="security_posture",
            commands=(
                "nvidia-smi",
                "docker version",
                "runc --version",
                "nvidia-container-toolkit --version",
            ),
        ),
        _kind("not_measured", "you", "site", "check_again", "blocking"),
        _kind(
            "bench_not_run",
            "you",
            "machine",
            "check_again",
            "blocking",
            commands=("nvidia-smi", "docker info", "df -h /var/lib/docker", JOURNAL_COMMAND),
        ),
        # ── The host is held ──
        _kind("job_failure_hold", "you", "machine", "confirm_fixed", "blocking"),
        _kind("identity_hold", "us", "nowhere", "contact_support", "blocking"),
        _kind("admin_hold", "us", "nowhere", "contact_support", "blocking"),
        _kind("fingerprint_drift", "you", "site", "check_again", "blocking"),
        # ── The host's state ──
        _kind(
            "offline",
            "you",
            "machine",
            "restart_agent",
            "blocking",
            commands=(STATUS_COMMAND, RESTART_COMMAND, JOURNAL_COMMAND),
        ),
        # Why a machine is offline, when the server or the worker knows.
        _kind(
            "credentials_refused",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=(UPDATE_COMMAND,),
        ),
        _kind(
            "gpu_lost",
            "you",
            "machine",
            "restart_agent",
            "blocking",
            commands=(
                "nvidia-smi",
                "sudo dmesg | grep -iE 'NVRM|Xid' | tail -n 20",
                "dkms status; uname -r",
                RESTART_COMMAND,
            ),
        ),
        _kind("paused", "you", "site", "resume", "warning"),
        _kind(
            "not_admitted",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=(UPDATE_COMMAND,),
        ),
        _kind("never_verified", "wait", "nowhere", "check_again", "info"),
        _kind("checking", "wait", "nowhere", "none", "info"),
        _kind("check_deferred", "wait", "nowhere", "none", "info"),
        _kind(
            "gpus_busy",
            "you",
            "machine",
            "check_again",
            "warning",
            commands=(GPU_PROCESSES_COMMAND,),
        ),
        _kind(
            "agent_update_available",
            "you",
            "site",
            "update_agent",
            "info",
            commands=(UPDATE_COMMAND,),
        ),
        _kind(
            "upgrade_failed",
            "you",
            "site",
            "update_agent",
            "warning",
            commands=(UPDATE_COMMAND, JOURNAL_COMMAND),
        ),
        _kind("verification_overdue", "wait", "site", "check_again", "warning"),
        # ── The installer stopped ──
        _kind("install_platform", "you", "machine", "rerun_install", "blocking"),
        _kind(
            "install_dependencies",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=(
                "sudo apt-get update",
                "sudo apt-get install -y python3 python3-venv curl openssl squid",
            ),
        ),
        _kind(
            "install_nvidia_driver",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=("nvidia-smi",),
        ),
        _kind(
            "install_docker",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=('sudo usermod -aG docker "$USER"', "docker info"),
        ),
        _kind(
            "install_nvidia_runtime",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=(
                "sudo nvidia-ctk runtime configure --runtime=docker",
                "sudo systemctl restart docker",
            ),
        ),
        _kind(
            "install_network",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=("curl -fsS https://xcelsior.ca/healthz", "curl -fsS https://api.ipify.org"),
        ),
        _kind("install_signature", "us", "nowhere", "contact_support", "blocking"),
        _kind("install_credentials", "you", "site", "rerun_install", "blocking"),
        _kind("install_enroll", "you", "site", "rerun_install", "blocking"),
        _kind(
            "install_service",
            "you",
            "machine",
            "rerun_install",
            "blocking",
            commands=(STATUS_COMMAND, JOURNAL_COMMAND),
        ),
        _kind(
            "install_no_heartbeat",
            "you",
            "machine",
            "restart_agent",
            "blocking",
            commands=(STATUS_COMMAND, JOURNAL_COMMAND),
        ),
        _kind("install_step_failed", "you", "machine", "rerun_install", "blocking"),
        # ── A rental ended badly ──
        _kind("rental_failed_renter", "renter", "nowhere", "none", "info"),
        _kind("rental_failed_host", "you", "machine", "check_again", "warning"),
        # ── The machine itself, as the worker finds it (agent 2.6.6) ──
        _kind("host_sleeps", "you", "machine", "none", "warning", commands=(SLEEP_OFF_COMMAND,)),
        _kind(
            "disk_low",
            "you",
            "machine",
            "none",
            "warning",
            commands=(DISK_USE_COMMAND, DISK_PRUNE_COMMAND),
        ),
        _kind(
            "docker_down",
            "you",
            "machine",
            "none",
            "blocking",
            commands=("sudo systemctl status docker --no-pager", "sudo systemctl restart docker"),
        ),
        _kind(
            "clock_skew",
            "you",
            "machine",
            "none",
            "warning",
            commands=("timedatectl status", "sudo timedatectl set-ntp true"),
        ),
        # The NVIDIA driver, as the worker finds it (agent 2.6.6).
        _kind(
            "driver_mismatch",
            "you",
            "machine",
            "none",
            "blocking",
            commands=(DRIVER_VERSION_COMMAND, "nvidia-smi"),
        ),
        # What the driver reports about the GPU (NVML Xid events, agent 2.6.6),
        # grouped by the action NVIDIA's Xid catalog gives.
        _kind("gpu_fell_off_bus", "you", "machine", "none", "blocking", commands=XID_COMMANDS),
        _kind(
            "gpu_memory_errors",
            "you",
            "machine",
            "none",
            "blocking",
            commands=("nvidia-smi -q -d ECC,ROW_REMAPPER",),
        ),
        _kind("gpu_needs_reset", "you", "machine", "none", "blocking", commands=XID_COMMANDS),
        # A failed thermal check whose cause is not heat.
        _kind(
            "thermal_power", "you", "machine", "check_again", "blocking", layer="thermal_stability"
        ),
        _kind(
            "gpu_unstable_under_load",
            "you",
            "machine",
            "check_again",
            "blocking",
            layer="thermal_stability",
            commands=XID_COMMANDS,
        ),
    )
}

#: Shield layer names, for every surface that draws the layers.
LAYER_NAMES: dict[str, dict[str, str]] = {
    "en": {
        "gpu_identity": "GPU identity",
        "cuda_readiness": "Driver and CUDA",
        "pcie_bandwidth": "PCIe link",
        "thermal_stability": "Cooling under load",
        "network_quality": "Internet connection",
        "allocatable_vram": "Usable GPU memory",
        "security_posture": "Security updates",
    },
    "fr": {
        "gpu_identity": "Identité du GPU",
        "cuda_readiness": "Pilote et CUDA",
        "pcie_bandwidth": "Liaison PCIe",
        "thermal_stability": "Refroidissement en charge",
        "network_quality": "Connexion Internet",
        "allocatable_vram": "Mémoire GPU utilisable",
        "security_posture": "Mises à jour de sécurité",
    },
}

#: What each layer proves, one line, shown under its name.
LAYER_PURPOSE: dict[str, dict[str, str]] = {
    "en": {
        "gpu_identity": "The GPU in the machine is the one renters are sold.",
        "cuda_readiness": "The NVIDIA driver and CUDA can run renters' work.",
        "pcie_bandwidth": "The card moves data to and from the machine at full speed.",
        "thermal_stability": "The card holds its speed for minutes at full load.",
        "network_quality": "Renters can reach the machine and move data quickly.",
        "allocatable_vram": "Renters get all the GPU memory the listing promises.",
        "security_posture": "Docker, runc and the NVIDIA toolkit have their security fixes.",
    },
    "fr": {
        "gpu_identity": "Le GPU de la machine est bien celui qui est vendu aux locataires.",
        "cuda_readiness": "Le pilote NVIDIA et CUDA peuvent exécuter le travail des locataires.",
        "pcie_bandwidth": "La carte échange les données avec la machine à pleine vitesse.",
        "thermal_stability": "La carte garde sa vitesse pendant des minutes à pleine charge.",
        "network_quality": "Les locataires joignent la machine et transfèrent vite leurs données.",
        "allocatable_vram": "Les locataires obtiennent toute la mémoire GPU promise.",
        "security_posture": "Docker, runc et la boîte à outils NVIDIA ont leurs correctifs de sécurité.",
    },
}

WHO_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "you": "You can fix this",
        "wait": "This clears by itself",
        "renter": "The renter caused this",
        "us": "We need to look at this",
    },
    "fr": {
        "you": "Vous pouvez corriger ceci",
        "wait": "Cela se règle tout seul",
        "renter": "Le locataire en est la cause",
        "us": "Nous devons examiner ceci",
    },
}

ACTION_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "check_again": "Check again now",
        "confirm_fixed": "I fixed it, check again",
        "update_agent": "Update the worker",
        "resume": "Resume rentals",
        "restart_agent": "Restart the worker",
        "rerun_install": "Run the installer again",
        "contact_support": "Email support",
        "none": "",
    },
    "fr": {
        "check_again": "Vérifier de nouveau",
        "confirm_fixed": "J'ai corrigé, vérifier",
        "update_agent": "Mettre à jour le worker",
        "resume": "Reprendre les locations",
        "restart_agent": "Redémarrer le worker",
        "rerun_install": "Relancer l'installation",
        "contact_support": "Écrire au soutien",
        "none": "",
    },
}

# Copy: ``title`` is a few words, ``plain`` says what happened and why, ``steps``
# are what to do, in order. ``{name}`` placeholders are facts passed to
# describe(); a fact that is missing reads as an empty string.
COPY: dict[str, dict[str, dict[str, Any]]] = {
    "en": {
        "gpu_identity": {
            "title": "The GPU does not match its listing",
            "plain": "The GPU we measured is not the one the listing names. Renters must get "
            "exactly the GPU they pay for, so this host gets no rentals until the two "
            "agree.",
            "steps": (
                "If you changed or added a card, edit the listing so the GPU model, memory and "
                "count match the machine.",
                "If the listing is right, make sure every listed card is seated and shows up in "
                "nvidia-smi.",
                "Then check again.",
            ),
        },
        "cuda_readiness": {
            "title": "This GPU is too old for renters' work",
            "plain": "The card's CUDA compute capability is below the minimum renters' containers "
            "need. GTX 10-series and older cards are below it. A driver update does not "
            "change a card's compute capability.",
            "steps": (
                "Run the command below: it shows each card's compute capability.",
                "Host a newer card (GTX 16-series, RTX 20-series or newer), then check again.",
            ),
        },
        "pcie_bandwidth": {
            "title": "The card's PCIe link is slow",
            "plain": "The card moves data to and from the machine slower than renters need. "
            "Usually the card sits in a narrow slot or on a riser, so renters' data loads "
            "slowly.",
            "steps": (
                "Move the card to a full-length x16 slot, directly on the motherboard.",
                "If it is on a riser or an external dock, connect it directly.",
                "In the BIOS, set the slot to its fastest PCIe generation (Auto or Gen 3/4).",
                "The command below shows the link's generation and width. Read it while the GPU "
                "is busy: an idle card slows its link to save power.",
                "Check again.",
            ),
        },
        "thermal_stability": {
            "title": "The card overheats or slows down under load",
            "plain": "Under a sustained load the card got too hot or slowed down. A card that "
            "throttles gives renters less than they pay for.",
            "steps": (
                "Clean the card's fans and heatsink and make sure the case has airflow.",
                "Check that the power supply can feed every card at full load.",
                "Let the machine cool down, then check again.",
            ),
        },
        "network_quality": {
            "title": "Your internet connection was too slow",
            "plain": "During the test your connection was too slow or too unsteady for renters. "
            "Often another device or a big download was using the connection at that "
            "moment.",
            "steps": (
                "Pause big downloads, uploads, backups and streams on the same connection.",
                "Use a wired Ethernet connection rather than Wi-Fi if you can.",
                "If it stays slow, restart your router or ask your internet provider.",
                "Check again. When only this test failed, the re-test measures the connection "
                "alone and takes a few minutes.",
            ),
        },
        "network_ping_missing": {
            "title": "The connection test needs ping",
            "plain": "The worker measures packet loss and jitter with the ping command, and this "
            "machine does not have it. The test could not measure, so it cannot pass.",
            "steps": (
                "Install ping (the command below covers Debian and Ubuntu).",
                "Check again.",
            ),
        },
        "network_ping_blocked": {
            "title": "Ping got no reply",
            "plain": "The worker's ping to Xcelsior got no reply while the rest of the connection "
            "worked, so the loss test could not measure. A firewall or router that drops "
            "ping (ICMP echo) usually causes this.",
            "steps": (
                "Allow outgoing ping (ICMP echo) to xcelsior.ca in the machine's firewall and on "
                "your router.",
                "Run the command below on the machine: replies must come back.",
                "Check again.",
            ),
        },
        "network_download_refused": {
            "title": "The speed test was refused",
            "plain": "Xcelsior's server refused the download the speed test uses, so the speed "
            "could not be measured. This is on our side, not your connection.",
            "steps": (
                "Check again in a minute.",
                "If it happens again, email support.",
            ),
        },
        "allocatable_vram": {
            "title": "Part of the GPU memory is in use",
            "plain": "Renters could not use all the GPU memory the listing promises. Something "
            "else on the machine is holding the rest.",
            "steps": (
                "Close apps using the GPU: games, browsers with hardware acceleration, other "
                "AI tools, a desktop session on that card.",
                "Run nvidia-smi: its process list shows what holds GPU memory, desktop programs "
                "included.",
                "Check again once it is free.",
            ),
        },
        "security_posture": {
            "title": "A security update is missing",
            "plain": "A part that keeps renters' containers isolated (Docker, runc or the NVIDIA "
            "Container Toolkit) is missing a security fix.",
            "steps": (
                "Update Docker and runc from Docker's repository or your distribution's packages, "
                "and the NVIDIA Container Toolkit from NVIDIA's repository. Update the NVIDIA "
                "driver if it is named.",
                "Pause new rentals and wait for running ones to end: restarting Docker stops "
                "them. Then restart Docker (sudo systemctl restart docker).",
                "Check again.",
            ),
        },
        "bench_not_run": {
            "title": "The GPU test could not run",
            "plain": "The worker could not run its GPU benchmark, so the check has no GPU results "
            "and the machine gets no rentals until one runs. The worker's line in the "
            "machine's log names the reason.",
            "steps": (
                "Run nvidia-smi on the machine: it must list every GPU without an error.",
                "Make sure Docker is running and has room for the test image (several GB under "
                "/var/lib/docker): the first check downloads it.",
                "Check again.",
            ),
        },
        "not_measured": {
            "title": "A check got no reading",
            "plain": "A check ({layer}) got no measurement from your machine. A check that cannot "
            "be measured cannot pass.",
            "steps": (
                "Make sure the worker is up to date.",
                "Check again. If it keeps happening, the worker's log says why.",
            ),
        },
        "job_failure_hold": {
            "title": "Paused after rentals failed on this machine",
            "plain": "{count} rentals failed because of a problem on this machine within an "
            "hour, so it takes no new rentals until you tell us the cause is fixed. This "
            "protects renters from a machine that keeps ending their work.",
            "steps": (
                "Read the failures below: they say what went wrong on the machine.",
                "Fix the cause (a crashed driver, a full disk, a GPU that dropped off the bus).",
                "When no rental is running, press I fixed it. The machine is checked at once, and "
                "a passing check puts it back on the market.",
            ),
        },
        "identity_hold": {
            "title": "Held for review: the GPU changed",
            "plain": "The GPU in this machine is not the one we recorded when it was first "
            "verified. We review this by hand to protect renters.",
            "steps": (
                "If you replaced or moved a card, tell support which card and when.",
                "We will clear the hold or ask you to register the new card.",
            ),
        },
        "admin_hold": {
            "title": "Held by Xcelsior",
            "plain": "An administrator paused this host.",
            "steps": ("Contact support to find out what is needed to lift it.",),
        },
        "fingerprint_drift": {
            "title": "The machine's hardware changed",
            "plain": "The GPU, driver or machine details are different from the last passing "
            "check, so we test it again before renting it out.",
            "steps": (
                "If you changed hardware on purpose, update the listing to match.",
                "Check again.",
            ),
        },
        "offline": {
            "title": "Your machine is offline",
            "plain": "We have not heard from the worker on this machine for {minutes} minutes. "
            "It gets no rentals while it is offline.",
            "steps": (
                "Make sure the machine is on and connected to the internet.",
                "On the machine, check the worker and restart it with the commands below.",
                "If it still does not come back, the worker's log says why.",
            ),
        },
        "credentials_refused": {
            "title": "Xcelsior refused the machine's key",
            "plain": "The worker on this machine reports with one of your account's keys that "
            "is not allowed to manage machines, so every report is refused and the machine "
            "shows offline.",
            "steps": (
                "Run the installer's update on the machine (command below): it connects the "
                "machine again.",
                "If it asks for a key, create one that can manage machines in Settings → "
                "API & SSH.",
            ),
        },
        "gpu_lost": {
            "title": "The worker cannot see the GPU",
            "plain": "The worker stopped because the NVIDIA driver did not answer: the GPU "
            "dropped off the bus, or the driver stopped working. It tries again every few "
            "seconds, and the machine shows offline until the GPU answers.",
            "steps": (
                "Run nvidia-smi on the machine. If it fails, the commands below show the "
                "driver's errors (Xid 79 means the card fell off the bus).",
                "If the system was just updated, the driver may not be built for the new "
                "kernel: dkms status lists the kernels it is built for, and sudo dkms "
                "autoinstall builds it for this one. A driver installed without DKMS is "
                "reinstalled instead.",
                "Reboot the machine. If the card still does not show, reseat it and its power "
                "cables, or reinstall the NVIDIA driver.",
                "Restart the worker once nvidia-smi lists the GPU.",
            ),
        },
        "paused": {
            "title": "You paused new rentals",
            "plain": "This machine is not taking new rentals because you paused it. Rentals "
            "already running keep going.",
            "steps": ("Resume when you are ready.",),
        },
        "not_admitted": {
            "title": "The machine was not admitted",
            "plain": "The machine connected, but Xcelsior cannot admit it to the pool yet.",
            "steps": (
                "Update the components named above.",
                "Run the installer's update, which restarts the worker and asks again.",
            ),
        },
        "never_verified": {
            "title": "Waiting for the first check",
            "plain": "The machine has not finished its first check yet. It runs by itself a "
            "few minutes after the worker starts and takes about 6 minutes, longer on a slow "
            "connection: the first check also downloads the test image.",
            "steps": ("Keep the machine on and connected. Nothing else is needed.",),
        },
        "checking": {
            "title": "Checking your machine now",
            "plain": "The worker is benchmarking the GPU and testing the connection. It takes "
            "about 6 minutes (longer the first time, while the test image downloads); each "
            "step shows in the log below as it happens.",
            "steps": ("Avoid heavy downloads or GPU work on the machine until it finishes.",),
        },
        "check_deferred": {
            "title": "The check waits for the rental to end",
            "plain": "A rental is running on this machine, and the check loads every GPU at full "
            "power, which would slow the renter's work. It starts by itself as soon as the "
            "machine is idle.",
            "steps": ("Nothing to do: the check runs when the rental ends.",),
        },
        "gpus_busy": {
            "title": "The GPU is busy with other work",
            "plain": "A program outside Xcelsior is using the GPU, so the check waits rather than "
            "measure a busy card. It starts by itself once the GPU is free.",
            "steps": (
                "Run the command below to see what is using each GPU, and close it.",
                "Check again, or wait: the check starts by itself once the GPU is free.",
            ),
        },
        "agent_update_available": {
            "title": "A worker update is available",
            "plain": "A newer release of the worker is out.",
            "steps": ("Press Update the worker, or run the command below on the machine.",),
        },
        "upgrade_failed": {
            "title": "The last worker update did not finish",
            "plain": "The last worker update did not complete on this machine. When it is "
            "online, it runs the release shown below.",
            "steps": (
                "Press Update the worker to try again.",
                "If it fails again, run the command below on the machine; it shows each step.",
            ),
        },
        "verification_overdue": {
            "title": "The daily check is overdue",
            "plain": "The machine's last passing check was {age} ago. Renters who ask for a "
            "verified machine skip it until it checks again.",
            "steps": ("Check again now.",),
        },
        "install_platform": {
            "title": "This machine cannot host yet",
            "plain": "The worker runs only on 64-bit Linux with systemd, and this machine is not "
            "one.",
            "steps": (
                "Use a 64-bit Linux machine with systemd (WSL2 works with systemd turned on).",
                "Run the installer again.",
            ),
        },
        "install_dependencies": {
            "title": "A program the installer needs is missing",
            "plain": "The installer needs python3, curl and openssl, and installs squid with apt to "
            "protect rented containers. One of them is missing or could not be installed.",
            "steps": (
                "Install the missing program (the commands below cover Debian and Ubuntu; on "
                "another distribution, use its package manager).",
                "Run the installer again.",
            ),
        },
        "install_nvidia_driver": {
            "title": "No working NVIDIA driver",
            "plain": "Renters' work runs on the NVIDIA driver, and the installer found none that "
            "works on this machine.",
            "steps": (
                "Install NVIDIA driver 550 or newer and reboot.",
                "Run nvidia-smi: it must list your GPU.",
                "Run the installer again.",
            ),
        },
        "install_docker": {
            "title": "Docker is not ready",
            "plain": "Each rental runs in a Docker container, and Docker is not installed, not "
            "running, or not usable by this user.",
            "steps": (
                "Install Docker Engine and start it.",
                "Add your user to the docker group (command below), then log out and back in.",
                "Run the installer again.",
            ),
        },
        "install_nvidia_runtime": {
            "title": "The NVIDIA Container Toolkit is missing",
            "plain": "Docker needs the NVIDIA Container Toolkit to give a container the GPU, and "
            "it is not set up.",
            "steps": (
                "Install the NVIDIA Container Toolkit for your distribution.",
                "Configure Docker to use it and restart Docker (commands below).",
                "Run the installer again.",
            ),
        },
        "install_network": {
            "title": "The installer could not reach Xcelsior",
            "plain": "The installer could not reach Xcelsior, or could not find this machine's "
            "public address, over this machine's connection.",
            "steps": (
                "Check the machine's internet connection and any firewall or proxy.",
                "Run the installer again.",
            ),
        },
        "install_signature": {
            "title": "The download did not verify",
            "plain": "A file the installer downloaded did not match its signature. The installer "
            "refuses files it cannot verify, to protect your machine.",
            "steps": (
                "Run the installer again in a few minutes.",
                "If it keeps failing, email support: it may be on our side.",
            ),
        },
        "install_credentials": {
            "title": "The machine has no key to connect with",
            "plain": "The installer has no valid API key for this machine, so it cannot connect it "
            "to your account.",
            "steps": (
                "Create an API key in Settings → API & SSH.",
                "Run the install command in a terminal and enter this machine's Host ID and the "
                "key when it asks.",
                "If ~/.xcelsior/worker.env exists without XCELSIOR_HOST_ID or a key, fix it or "
                "remove it first.",
            ),
        },
        "install_enroll": {
            "title": "The machine could not join your account",
            "plain": "Xcelsior refused to add this machine to your account.",
            "steps": (
                "Check that the host is registered on this page under your account.",
                "Run the installer again.",
            ),
        },
        "install_service": {
            "title": "The worker service did not start",
            "plain": "The installer set up the worker, but its system service did not start.",
            "steps": (
                "Run the commands below on the machine to see why.",
                "Run the installer again.",
            ),
        },
        "install_no_heartbeat": {
            "title": "The worker started but never checked in",
            "plain": "The installer finished, but we heard nothing from the worker within "
            "90 seconds.",
            "steps": (
                "Run the commands below on the machine: the log says why.",
                "Restart the worker once the cause is fixed.",
            ),
        },
        "install_step_failed": {
            "title": "The installer stopped",
            "plain": "One of the installer's steps failed.",
            "steps": (
                "Read the last lines of the install log below.",
                "Fix what they name and run the installer again.",
            ),
        },
        "rental_failed_renter": {
            "title": "A rental ended because of the renter's work",
            "plain": "A rental on this machine ended with an error in the renter's own program. "
            "Nothing on your machine was wrong, and it does not count against you.",
            "steps": ("Nothing to do.",),
        },
        "rental_failed_host": {
            "title": "A rental failed because of this machine",
            "plain": "A rental ended because of a problem on this machine. {count} of these within "
            "an hour pause the machine.",
            "steps": (
                "Fix what the failure names.",
                "Check again to confirm the machine is healthy.",
            ),
        },
        "host_sleeps": {
            "title": "This machine went to sleep",
            "plain": "The machine was asleep for {minutes} minutes. While it sleeps it cannot "
            "report in or take rentals, and a rental running on it is interrupted.",
            "steps": (
                "Turn off sleep with the command below, so the machine stays awake when it is "
                "idle or a laptop's lid closes.",
                "Keep a laptop plugged in.",
            ),
        },
        "disk_low": {
            "title": "This machine is low on disk space",
            "plain": "The disk Docker keeps images on is nearly full. A rental whose image does "
            "not fit fails, and that counts against the machine.",
            "steps": (
                "See what uses the space with the first command below.",
                "Remove the images no rental uses with the second command, or free space on "
                "that disk.",
            ),
        },
        "docker_down": {
            "title": "Docker is not running",
            "plain": "The worker cannot reach Docker on this machine, so it cannot start a "
            "rental. A rental placed on it now fails, and that counts against the machine.",
            "steps": (
                "Start Docker with the second command below, then check it with the first.",
                "If it will not start, its log says why: sudo journalctl -u docker -n 50.",
            ),
        },
        "clock_skew": {
            "title": "This machine's clock is wrong",
            "plain": "The machine's clock differs from Xcelsior's by more than two minutes. "
            "Secure connections and signed updates check the time, so they can fail.",
            "steps": (
                "Turn on automatic time with the second command below.",
                "Check with the first command that the clock says it is synchronized.",
            ),
        },
        "driver_mismatch": {
            "title": "The NVIDIA driver was updated but not loaded",
            "plain": "The NVIDIA driver on this machine was updated while it ran, and the old "
            "version is still loaded. Programs started since the update cannot use the GPU, so "
            "a rental placed on it fails until the machine restarts.",
            "steps": (
                "Restart the machine when no rental is running: it loads the updated driver.",
                "Check with nvidia-smi that the GPU answers. The worker starts again with the "
                "machine.",
                "Update the NVIDIA driver only when you can restart right after, so this does "
                "not happen during a rental.",
            ),
        },
        "gpu_fell_off_bus": {
            "title": "The GPU dropped off the PCIe bus",
            "plain": "The driver reported that the GPU stopped answering on the PCIe bus. Rentals "
            "on it stop, and it takes no new ones until the machine restarts. NVIDIA names the "
            "PCIe link as the usual cause: how the card is seated, a riser, or its power.",
            "steps": (
                "Shut the machine down, then reseat the card and its power cables. If it sits on "
                "a riser, try it in a slot on the board.",
                "Make sure the power supply can feed the card at full load, with no splitters on "
                "its power cables.",
                "If it happens again after that, the card may be failing: contact its seller or "
                "maker.",
            ),
        },
        "gpu_memory_errors": {
            "title": "The GPU reported memory errors it could not correct",
            "plain": "The driver reported errors in the GPU's memory that could not be corrected. "
            "Work on this card cannot be trusted until it is reset, and errors that come back "
            "mean its memory is failing.",
            "steps": (
                "Restart the machine when no rental is running: it resets the GPU.",
                "If the errors come back, the card's memory is failing: contact its seller or "
                "maker.",
            ),
        },
        "gpu_needs_reset": {
            "title": "The GPU stopped working properly and needs a reset",
            "plain": "The driver reported that the GPU's own controller stopped or timed out. "
            "Until the GPU is reset, rentals on it can fail or hang.",
            "steps": (
                "Restart the machine when no rental is running: it resets the GPU.",
                "If it happens again, update the NVIDIA driver, then restart.",
                "If it keeps happening, contact Xcelsior support with what the second command "
                "below shows.",
            ),
        },
        "thermal_power": {
            "title": "The card is short of power under load",
            "plain": "Under a sustained load the card slowed down because of its power, not its "
            "temperature: the hardware power brake or slowdown was on. A card that slows down "
            "gives renters less than they pay for.",
            "steps": (
                "Check that the power supply can feed every card at full load.",
                "Connect each of the card's power sockets with its own cable from the power "
                "supply, not a splitter or one cable chained to two sockets.",
                "Check again once the power is fixed.",
            ),
        },
        "gpu_unstable_under_load": {
            "title": "A card's test stopped under full load",
            "plain": "The GPU test did not finish on a card while every card was under load. A "
            "card that cannot hold a full load fails rentals.",
            "steps": (
                "Remove any overclock or undervolt on the card.",
                "Check that the power supply can feed every card at full load.",
                "Check again. If the test stops again, the commands below show the driver's "
                "errors, and the card may be failing.",
            ),
        },
    },
    "fr": {
        "gpu_identity": {
            "title": "Le GPU ne correspond pas à l'annonce",
            "plain": "Le GPU mesuré n'est pas celui que nomme l'annonce. Les locataires doivent "
            "obtenir exactement le GPU qu'ils paient : cet hôte ne reçoit aucune location "
            "tant que les deux ne concordent pas.",
            "steps": (
                "Si vous avez changé ou ajouté une carte, modifiez l'annonce pour que le modèle, "
                "la mémoire et le nombre de GPU correspondent à la machine.",
                "Si l'annonce est juste, vérifiez que chaque carte est bien installée et "
                "apparaît dans nvidia-smi.",
                "Vérifiez ensuite de nouveau.",
            ),
        },
        "cuda_readiness": {
            "title": "Ce GPU est trop ancien pour le travail des locataires",
            "plain": "La capacité de calcul CUDA de la carte est inférieure au minimum dont les "
            "conteneurs des locataires ont besoin. Les cartes GTX série 10 et antérieures "
            "sont en dessous. Une mise à jour du pilote ne change pas la capacité de calcul "
            "d'une carte.",
            "steps": (
                "Lancez la commande ci-dessous : elle affiche la capacité de calcul de chaque "
                "carte.",
                "Hébergez une carte plus récente (GTX série 16, RTX série 20 ou plus récente), "
                "puis vérifiez de nouveau.",
            ),
        },
        "pcie_bandwidth": {
            "title": "La liaison PCIe de la carte est lente",
            "plain": "La carte échange les données avec la machine plus lentement que ce dont les "
            "locataires ont besoin. En général, la carte est sur un emplacement étroit ou "
            "un riser, et les données des locataires se chargent lentement.",
            "steps": (
                "Placez la carte dans un emplacement x16 pleine longueur, directement sur la "
                "carte mère.",
                "Si elle est sur un riser ou un boîtier externe, branchez-la directement.",
                "Dans le BIOS, réglez l'emplacement sur sa génération PCIe la plus rapide (Auto "
                "ou Gen 3/4).",
                "La commande ci-dessous affiche la génération et la largeur de la liaison. "
                "Lisez-la pendant que le GPU travaille : une carte au repos ralentit sa liaison "
                "pour économiser l'énergie.",
                "Vérifiez de nouveau.",
            ),
        },
        "thermal_stability": {
            "title": "La carte chauffe trop ou ralentit en charge",
            "plain": "En charge prolongée, la carte a trop chauffé ou ralenti. Une carte qui "
            "ralentit donne aux locataires moins que ce qu'ils paient.",
            "steps": (
                "Nettoyez les ventilateurs et le radiateur de la carte et assurez une bonne "
                "circulation d'air dans le boîtier.",
                "Vérifiez que l'alimentation peut fournir toutes les cartes à pleine charge.",
                "Laissez la machine refroidir, puis vérifiez de nouveau.",
            ),
        },
        "network_quality": {
            "title": "Votre connexion Internet était trop lente",
            "plain": "Pendant le test, votre connexion était trop lente ou trop instable pour les "
            "locataires. Souvent, un autre appareil ou un gros téléchargement utilisait "
            "la connexion à ce moment-là.",
            "steps": (
                "Mettez en pause les gros téléchargements, envois, sauvegardes et diffusions "
                "sur la même connexion.",
                "Utilisez une connexion Ethernet filaire plutôt que le Wi-Fi si possible.",
                "Si elle reste lente, redémarrez votre routeur ou contactez votre fournisseur "
                "Internet.",
                "Vérifiez de nouveau. Quand seul ce test a échoué, la nouvelle vérification ne "
                "mesure que la connexion et prend quelques minutes.",
            ),
        },
        "network_ping_missing": {
            "title": "Le test de connexion a besoin de ping",
            "plain": "Le worker mesure la perte de paquets et la gigue avec la commande ping, et "
            "cette machine ne l'a pas. Le test n'a rien pu mesurer : il ne peut pas réussir.",
            "steps": (
                "Installez ping (la commande ci-dessous couvre Debian et Ubuntu).",
                "Vérifiez de nouveau.",
            ),
        },
        "network_ping_blocked": {
            "title": "Le ping n'a reçu aucune réponse",
            "plain": "Le ping du worker vers Xcelsior n'a reçu aucune réponse alors que le reste de "
            "la connexion fonctionnait : le test de perte n'a rien pu mesurer. C'est en "
            "général un pare-feu ou un routeur qui bloque le ping (écho ICMP).",
            "steps": (
                "Autorisez le ping sortant (écho ICMP) vers xcelsior.ca dans le pare-feu de la "
                "machine et sur votre routeur.",
                "Lancez la commande ci-dessous sur la machine : des réponses doivent revenir.",
                "Vérifiez de nouveau.",
            ),
        },
        "network_download_refused": {
            "title": "Le test de vitesse a été refusé",
            "plain": "Le serveur de Xcelsior a refusé le téléchargement qu'utilise le test de "
            "vitesse : la vitesse n'a pas pu être mesurée. Le problème vient de chez nous, "
            "pas de votre connexion.",
            "steps": (
                "Vérifiez de nouveau dans une minute.",
                "Si cela se reproduit, écrivez au soutien.",
            ),
        },
        "allocatable_vram": {
            "title": "Une partie de la mémoire GPU est occupée",
            "plain": "Les locataires ne pouvaient pas utiliser toute la mémoire GPU promise par "
            "l'annonce. Autre chose sur la machine retient le reste.",
            "steps": (
                "Fermez les applications qui utilisent le GPU : jeux, navigateurs avec "
                "accélération matérielle, autres outils d'IA, session de bureau sur cette carte.",
                "Lancez nvidia-smi : sa liste de processus montre ce qui occupe la mémoire GPU, "
                "programmes du bureau compris.",
                "Vérifiez de nouveau une fois la mémoire libérée.",
            ),
        },
        "security_posture": {
            "title": "Une mise à jour de sécurité manque",
            "plain": "Un composant qui isole les conteneurs des locataires (Docker, runc ou la "
            "boîte à outils NVIDIA Container Toolkit) : il lui manque un correctif de sécurité.",
            "steps": (
                "Mettez à jour Docker et runc depuis le dépôt de Docker ou les paquets de votre "
                "distribution, et la boîte à outils NVIDIA Container Toolkit depuis le dépôt de "
                "NVIDIA. Mettez à jour le pilote NVIDIA s'il est nommé.",
                "Mettez les nouvelles locations en pause et attendez la fin de celles en cours : "
                "redémarrer Docker les arrête. Redémarrez ensuite Docker (sudo systemctl restart "
                "docker).",
                "Vérifiez de nouveau.",
            ),
        },
        "bench_not_run": {
            "title": "Le test du GPU n'a pas pu s'exécuter",
            "plain": "Le worker n'a pas pu lancer son banc d'essai GPU : la vérification n'a aucun "
            "résultat GPU et la machine ne reçoit aucune location tant qu'il n'a pas tourné. "
            "La ligne du worker dans le journal de la machine en donne la raison.",
            "steps": (
                "Lancez nvidia-smi sur la machine : il doit afficher chaque GPU sans erreur.",
                "Vérifiez que Docker tourne et a de la place pour l'image de test (plusieurs Go "
                "sous /var/lib/docker) : la première vérification la télécharge.",
                "Vérifiez de nouveau.",
            ),
        },
        "not_measured": {
            "title": "Une vérification n'a obtenu aucune mesure",
            "plain": "Une vérification ({layer}) n'a reçu aucune mesure de votre machine. Une "
            "vérification qui ne peut pas mesurer ne peut pas réussir.",
            "steps": (
                "Assurez-vous que le worker est à jour.",
                "Vérifiez de nouveau. Si cela se répète, le journal du worker indique pourquoi.",
            ),
        },
        "job_failure_hold": {
            "title": "En pause après des locations échouées sur cette machine",
            "plain": "{count} locations ont échoué en une heure à cause d'un problème sur cette "
            "machine; elle ne prend donc aucune nouvelle location tant que vous ne nous dites "
            "pas que la cause est corrigée. Cela protège les locataires d'une machine qui "
            "interrompt leur travail.",
            "steps": (
                "Lisez les échecs ci-dessous : ils indiquent ce qui n'allait pas sur la machine.",
                "Corrigez la cause (pilote planté, disque plein, GPU disparu du bus).",
                "Quand aucune location ne tourne, appuyez sur J'ai corrigé. La machine est vérifiée "
                "aussitôt, et une vérification réussie la remet sur le marché.",
            ),
        },
        "identity_hold": {
            "title": "En attente d'examen : le GPU a changé",
            "plain": "Le GPU de cette machine n'est pas celui que nous avons enregistré lors de sa "
            "première vérification. Nous examinons ce cas à la main pour protéger les "
            "locataires.",
            "steps": (
                "Si vous avez remplacé ou déplacé une carte, indiquez au soutien laquelle et "
                "quand.",
                "Nous lèverons la retenue ou vous demanderons d'enregistrer la nouvelle carte.",
            ),
        },
        "admin_hold": {
            "title": "Retenu par Xcelsior",
            "plain": "Un administrateur a mis cet hôte en pause.",
            "steps": ("Contactez le soutien pour savoir ce qu'il faut pour la lever.",),
        },
        "fingerprint_drift": {
            "title": "Le matériel de la machine a changé",
            "plain": "Le GPU, le pilote ou les détails de la machine diffèrent de la dernière "
            "vérification réussie : nous la testons de nouveau avant de la louer.",
            "steps": (
                "Si vous avez changé le matériel volontairement, mettez l'annonce à jour.",
                "Vérifiez de nouveau.",
            ),
        },
        "offline": {
            "title": "Votre machine est hors ligne",
            "plain": "Nous n'avons pas de nouvelles du worker de cette machine depuis {minutes} "
            "minutes. Elle ne reçoit aucune location tant qu'elle est hors ligne.",
            "steps": (
                "Vérifiez que la machine est allumée et connectée à Internet.",
                "Sur la machine, vérifiez le worker et redémarrez-le avec les commandes "
                "ci-dessous.",
                "S'il ne revient toujours pas, le journal du worker indique pourquoi.",
            ),
        },
        "credentials_refused": {
            "title": "Xcelsior a refusé la clé de la machine",
            "plain": "Le worker de cette machine se signale avec une clé de votre compte qui "
            "n'a pas le droit de gérer des machines : chaque rapport est refusé et la machine "
            "apparaît hors ligne.",
            "steps": (
                "Lancez la mise à jour de l'installateur sur la machine (commande ci-dessous) : "
                "elle reconnecte la machine.",
                "Si elle demande une clé, créez-en une qui peut gérer des machines dans "
                "Paramètres → API et SSH.",
            ),
        },
        "gpu_lost": {
            "title": "Le worker ne voit pas le GPU",
            "plain": "Le worker s'est arrêté parce que le pilote NVIDIA ne répondait pas : le GPU "
            "a disparu du bus ou le pilote a cessé de fonctionner. Il réessaie toutes les "
            "quelques secondes, et la machine apparaît hors ligne tant que le GPU ne répond "
            "pas.",
            "steps": (
                "Lancez nvidia-smi sur la machine. S'il échoue, les commandes ci-dessous "
                "affichent les erreurs du pilote (Xid 79 signifie que la carte a quitté le bus).",
                "Si le système vient d'être mis à jour, le pilote n'est peut-être pas compilé "
                "pour le nouveau noyau : dkms status liste les noyaux pour lesquels il l'est, et "
                "sudo dkms autoinstall le compile pour celui-ci. Un pilote installé sans DKMS se "
                "réinstalle.",
                "Redémarrez la machine. Si la carte n'apparaît toujours pas, réinstallez-la avec "
                "ses câbles d'alimentation, ou réinstallez le pilote NVIDIA.",
                "Redémarrez le worker une fois que nvidia-smi affiche le GPU.",
            ),
        },
        "paused": {
            "title": "Vous avez mis les nouvelles locations en pause",
            "plain": "Cette machine ne prend pas de nouvelles locations parce que vous l'avez "
            "mise en pause. Les locations en cours continuent.",
            "steps": ("Reprenez quand vous êtes prêt.",),
        },
        "not_admitted": {
            "title": "La machine n'a pas été admise",
            "plain": "La machine s'est connectée, mais Xcelsior ne peut pas encore l'admettre dans "
            "le parc.",
            "steps": (
                "Mettez à jour les composants nommés ci-dessus.",
                "Lancez la mise à jour de l'installateur, qui redémarre le worker et redemande "
                "l'admission.",
            ),
        },
        "never_verified": {
            "title": "En attente de la première vérification",
            "plain": "La machine n'a pas encore terminé sa première vérification. Elle démarre "
            "seule quelques minutes après le worker et dure environ 6 minutes, davantage sur une "
            "connexion lente : la première vérification télécharge aussi l'image de test.",
            "steps": ("Gardez la machine allumée et connectée. Rien d'autre n'est nécessaire.",),
        },
        "checking": {
            "title": "Vérification de votre machine en cours",
            "plain": "Le worker mesure le GPU et teste la connexion. Cela prend environ "
            "6 minutes (davantage la première fois, le temps de télécharger l'image de test); "
            "chaque étape s'affiche dans le journal ci-dessous au moment où elle se produit.",
            "steps": (
                "Évitez les gros téléchargements ou le travail GPU sur la machine jusqu'à la fin.",
            ),
        },
        "check_deferred": {
            "title": "La vérification attend la fin de la location",
            "plain": "Une location tourne sur cette machine, et la vérification pousse chaque GPU "
            "à pleine puissance, ce qui ralentirait le travail du locataire. Elle démarre "
            "seule dès que la machine est libre.",
            "steps": ("Rien à faire : la vérification démarre à la fin de la location.",),
        },
        "gpus_busy": {
            "title": "Le GPU est occupé par d'autres tâches",
            "plain": "Un programme extérieur à Xcelsior utilise le GPU : la vérification attend "
            "plutôt que de mesurer une carte occupée. Elle démarre seule dès que le GPU est "
            "libre.",
            "steps": (
                "Lancez la commande ci-dessous pour voir ce qui utilise chaque GPU, et fermez-le.",
                "Vérifiez de nouveau, ou attendez : la vérification démarre seule dès que le GPU "
                "est libre.",
            ),
        },
        "agent_update_available": {
            "title": "Une mise à jour du worker est disponible",
            "plain": "Une nouvelle version du worker est sortie.",
            "steps": (
                "Appuyez sur Mettre à jour le worker, ou lancez la commande ci-dessous sur la "
                "machine.",
            ),
        },
        "upgrade_failed": {
            "title": "La dernière mise à jour du worker n'a pas abouti",
            "plain": "La dernière mise à jour du worker ne s'est pas terminée sur cette machine. "
            "Quand elle est en ligne, elle exécute la version indiquée ci-dessous.",
            "steps": (
                "Appuyez sur Mettre à jour le worker pour réessayer.",
                "Si elle échoue encore, lancez la commande ci-dessous sur la machine; elle "
                "affiche chaque étape.",
            ),
        },
        "verification_overdue": {
            "title": "La vérification quotidienne est en retard",
            "plain": "La dernière vérification réussie de la machine date de {age}. Les "
            "locataires qui demandent une machine vérifiée l'écartent jusqu'à la prochaine.",
            "steps": ("Vérifiez de nouveau maintenant.",),
        },
        "install_platform": {
            "title": "Cette machine ne peut pas encore héberger",
            "plain": "Le worker ne fonctionne que sur Linux 64 bits avec systemd, et cette machine "
            "n'en est pas une.",
            "steps": (
                "Utilisez une machine Linux 64 bits avec systemd (WSL2 fonctionne si systemd "
                "est activé).",
                "Relancez l'installation.",
            ),
        },
        "install_dependencies": {
            "title": "Il manque un programme à l'installateur",
            "plain": "L'installateur a besoin de python3, curl et openssl, et installe squid avec "
            "apt pour protéger les conteneurs loués. L'un d'eux manque ou n'a pas pu être "
            "installé.",
            "steps": (
                "Installez le programme manquant (les commandes ci-dessous couvrent Debian et "
                "Ubuntu; sur une autre distribution, utilisez son gestionnaire de paquets).",
                "Relancez l'installation.",
            ),
        },
        "install_nvidia_driver": {
            "title": "Aucun pilote NVIDIA fonctionnel",
            "plain": "Le travail des locataires s'exécute sur le pilote NVIDIA, et l'installateur "
            "n'en a trouvé aucun qui fonctionne sur cette machine.",
            "steps": (
                "Installez le pilote NVIDIA 550 ou plus récent et redémarrez.",
                "Lancez nvidia-smi : il doit afficher votre GPU.",
                "Relancez l'installation.",
            ),
        },
        "install_docker": {
            "title": "Docker n'est pas prêt",
            "plain": "Chaque location s'exécute dans un conteneur Docker, et Docker n'est pas "
            "installé, pas démarré ou pas utilisable par cet utilisateur.",
            "steps": (
                "Installez Docker Engine et démarrez-le.",
                "Ajoutez votre utilisateur au groupe docker (commande ci-dessous), puis "
                "déconnectez-vous et reconnectez-vous.",
                "Relancez l'installation.",
            ),
        },
        "install_nvidia_runtime": {
            "title": "La boîte à outils NVIDIA Container Toolkit manque",
            "plain": "Docker a besoin de la boîte à outils NVIDIA Container Toolkit pour donner le "
            "GPU à un conteneur, et elle n'est pas configurée.",
            "steps": (
                "Installez NVIDIA Container Toolkit pour votre distribution.",
                "Configurez Docker pour l'utiliser et redémarrez Docker (commandes ci-dessous).",
                "Relancez l'installation.",
            ),
        },
        "install_network": {
            "title": "L'installateur n'a pas pu joindre Xcelsior",
            "plain": "L'installateur n'a pas pu joindre Xcelsior, ou n'a pas trouvé l'adresse "
            "publique de cette machine, par sa connexion.",
            "steps": (
                "Vérifiez la connexion Internet de la machine et tout pare-feu ou mandataire.",
                "Relancez l'installation.",
            ),
        },
        "install_signature": {
            "title": "Le téléchargement n'a pas été vérifié",
            "plain": "Un fichier téléchargé par l'installateur ne correspondait pas à sa "
            "signature. L'installateur refuse les fichiers qu'il ne peut pas vérifier, "
            "pour protéger votre machine.",
            "steps": (
                "Relancez l'installation dans quelques minutes.",
                "Si l'échec persiste, écrivez au soutien : le problème peut venir de chez nous.",
            ),
        },
        "install_credentials": {
            "title": "La machine n'a pas de clé pour se connecter",
            "plain": "L'installateur n'a aucune clé d'API valide pour cette machine : il ne peut pas "
            "la relier à votre compte.",
            "steps": (
                "Créez une clé d'API dans Paramètres → API et SSH.",
                "Lancez la commande d'installation dans un terminal et saisissez l'ID d'hôte de "
                "cette machine et la clé quand elle les demande.",
                "Si ~/.xcelsior/worker.env existe sans XCELSIOR_HOST_ID ni clé, corrigez-le ou "
                "supprimez-le d'abord.",
            ),
        },
        "install_enroll": {
            "title": "La machine n'a pas pu rejoindre votre compte",
            "plain": "Xcelsior a refusé d'ajouter cette machine à votre compte.",
            "steps": (
                "Vérifiez que l'hôte est enregistré sur cette page sous votre compte.",
                "Relancez l'installation.",
            ),
        },
        "install_service": {
            "title": "Le service worker n'a pas démarré",
            "plain": "L'installateur a mis en place le worker, mais son service système n'a pas "
            "démarré.",
            "steps": (
                "Lancez les commandes ci-dessous sur la machine pour en voir la cause.",
                "Relancez l'installation.",
            ),
        },
        "install_no_heartbeat": {
            "title": "Le worker a démarré mais ne s'est jamais signalé",
            "plain": "L'installation s'est terminée, mais nous n'avons reçu aucune nouvelle du "
            "worker en 90 secondes.",
            "steps": (
                "Lancez les commandes ci-dessous sur la machine : le journal indique pourquoi.",
                "Redémarrez le worker une fois la cause corrigée.",
            ),
        },
        "install_step_failed": {
            "title": "L'installation s'est arrêtée",
            "plain": "Une des étapes de l'installateur a échoué.",
            "steps": (
                "Lisez les dernières lignes du journal d'installation ci-dessous.",
                "Corrigez ce qu'elles indiquent et relancez l'installation.",
            ),
        },
        "rental_failed_renter": {
            "title": "Une location s'est terminée à cause du travail du locataire",
            "plain": "Une location sur cette machine s'est terminée par une erreur dans le propre "
            "programme du locataire. Rien n'allait mal sur votre machine, et cela ne "
            "compte pas contre vous.",
            "steps": ("Rien à faire.",),
        },
        "rental_failed_host": {
            "title": "Une location a échoué à cause de cette machine",
            "plain": "Une location s'est terminée à cause d'un problème sur cette machine. {count} "
            "échecs de ce type en une heure mettent la machine en pause.",
            "steps": (
                "Corrigez ce que l'échec indique.",
                "Vérifiez de nouveau pour confirmer que la machine est en bonne santé.",
            ),
        },
        "host_sleeps": {
            "title": "Cette machine s'est mise en veille",
            "plain": "La machine est restée en veille {minutes} minutes. Pendant sa veille, elle "
            "ne peut ni se signaler ni prendre de locations, et une location en cours est "
            "interrompue.",
            "steps": (
                "Désactivez la veille avec la commande ci-dessous : la machine reste éveillée "
                "quand elle est inactive ou que l'écran d'un portable est rabattu.",
                "Laissez un portable branché sur le secteur.",
            ),
        },
        "disk_low": {
            "title": "Cette machine manque d'espace disque",
            "plain": "Le disque où Docker garde les images est presque plein. Une location dont "
            "l'image ne tient pas échoue, et cela compte contre la machine.",
            "steps": (
                "Voyez ce qui occupe l'espace avec la première commande ci-dessous.",
                "Supprimez les images qu'aucune location n'utilise avec la deuxième commande, "
                "ou libérez de l'espace sur ce disque.",
            ),
        },
        "docker_down": {
            "title": "Docker ne tourne pas",
            "plain": "Le worker n'arrive pas à joindre Docker sur cette machine : il ne peut "
            "démarrer aucune location. Une location placée maintenant échoue, et cela compte "
            "contre la machine.",
            "steps": (
                "Démarrez Docker avec la deuxième commande ci-dessous, puis vérifiez-le avec "
                "la première.",
                "S'il ne démarre pas, son journal dit pourquoi : sudo journalctl -u docker -n 50.",
            ),
        },
        "clock_skew": {
            "title": "L'horloge de cette machine est fausse",
            "plain": "L'horloge de la machine diffère de celle de Xcelsior de plus de deux "
            "minutes. Les connexions sécurisées et les mises à jour signées vérifient l'heure : "
            "elles peuvent échouer.",
            "steps": (
                "Activez l'heure automatique avec la deuxième commande ci-dessous.",
                "Vérifiez avec la première commande que l'horloge est synchronisée.",
            ),
        },
        "driver_mismatch": {
            "title": "Le pilote NVIDIA a été mis à jour mais pas chargé",
            "plain": "Le pilote NVIDIA de cette machine a été mis à jour pendant qu'elle tournait, "
            "et l'ancienne version est toujours chargée. Les programmes lancés depuis la mise à "
            "jour ne peuvent pas utiliser le GPU : une location placée dessus échoue jusqu'au "
            "redémarrage de la machine.",
            "steps": (
                "Redémarrez la machine quand aucune location ne tourne : elle charge le pilote "
                "mis à jour.",
                "Vérifiez avec nvidia-smi que le GPU répond. Le worker redémarre avec la machine.",
                "Mettez à jour le pilote NVIDIA seulement quand vous pouvez redémarrer juste "
                "après, pour que cela n'arrive pas pendant une location.",
            ),
        },
        "gpu_fell_off_bus": {
            "title": "Le GPU a quitté le bus PCIe",
            "plain": "Le pilote a signalé que le GPU ne répondait plus sur le bus PCIe. Les "
            "locations qui l'utilisent s'arrêtent, et il n'en prend plus jusqu'au redémarrage de "
            "la machine. NVIDIA désigne le lien PCIe comme cause habituelle : la façon dont la "
            "carte est enfichée, une rallonge, ou son alimentation.",
            "steps": (
                "Éteignez la machine, puis réinstallez la carte et ses câbles d'alimentation. Si "
                "elle est sur une rallonge, essayez-la dans un emplacement de la carte mère.",
                "Assurez-vous que l'alimentation peut fournir la carte à pleine charge, sans "
                "répartiteur sur ses câbles.",
                "Si cela recommence ensuite, la carte est peut-être défaillante : contactez son "
                "vendeur ou son fabricant.",
            ),
        },
        "gpu_memory_errors": {
            "title": "Le GPU a signalé des erreurs mémoire impossibles à corriger",
            "plain": "Le pilote a signalé dans la mémoire du GPU des erreurs qui n'ont pas pu être "
            "corrigées. Le travail fait sur cette carte n'est pas fiable tant qu'elle n'est pas "
            "réinitialisée, et des erreurs qui reviennent signifient que sa mémoire est "
            "défaillante.",
            "steps": (
                "Redémarrez la machine quand aucune location ne tourne : cela réinitialise le "
                "GPU.",
                "Si les erreurs reviennent, la mémoire de la carte est défaillante : contactez "
                "son vendeur ou son fabricant.",
            ),
        },
        "gpu_needs_reset": {
            "title": "Le GPU ne fonctionne plus correctement et doit être réinitialisé",
            "plain": "Le pilote a signalé que le contrôleur interne du GPU s'est arrêté ou n'a pas "
            "répondu à temps. Tant que le GPU n'est pas réinitialisé, les locations qui "
            "l'utilisent peuvent échouer ou se bloquer.",
            "steps": (
                "Redémarrez la machine quand aucune location ne tourne : cela réinitialise le "
                "GPU.",
                "Si cela recommence, mettez à jour le pilote NVIDIA, puis redémarrez.",
                "Si cela continue, contactez le support Xcelsior avec ce qu'affiche la deuxième "
                "commande ci-dessous.",
            ),
        },
        "thermal_power": {
            "title": "La carte manque d'alimentation en charge",
            "plain": "En charge prolongée, la carte a ralenti à cause de son alimentation, pas de "
            "sa température : le frein ou le ralentissement matériel d'alimentation était actif. "
            "Une carte qui ralentit donne aux locataires moins que ce qu'ils paient.",
            "steps": (
                "Vérifiez que l'alimentation peut fournir toutes les cartes à pleine charge.",
                "Branchez chaque prise d'alimentation de la carte avec son propre câble depuis "
                "l'alimentation, sans répartiteur ni câble partagé entre deux prises.",
                "Vérifiez de nouveau une fois l'alimentation corrigée.",
            ),
        },
        "gpu_unstable_under_load": {
            "title": "Le test d'une carte s'est arrêté en pleine charge",
            "plain": "Le test du GPU ne s'est pas terminé sur une carte pendant que toutes les "
            "cartes étaient en charge. Une carte qui ne tient pas une pleine charge fait échouer "
            "les locations.",
            "steps": (
                "Retirez tout surcadençage ou sous-voltage de la carte.",
                "Vérifiez que l'alimentation peut fournir toutes les cartes à pleine charge.",
                "Vérifiez de nouveau. Si le test s'arrête encore, les commandes ci-dessous "
                "affichent les erreurs du pilote, et la carte est peut-être défaillante.",
            ),
        },
    },
}


#: One to three words per issue: the word bubble beside the Xcel AI button and
#: the sidebar's tooltip, where a title does not fit.
SHORT: dict[str, dict[str, str]] = {
    "en": {
        "gpu_identity": "GPU mismatch",
        "cuda_readiness": "GPU too old",
        "pcie_bandwidth": "PCIe link slow",
        "thermal_stability": "GPU overheating",
        "network_quality": "Internet too slow",
        "network_ping_missing": "Ping missing",
        "network_ping_blocked": "Ping blocked",
        "network_download_refused": "Speed test refused",
        "allocatable_vram": "GPU memory in use",
        "security_posture": "Security update",
        "not_measured": "Check incomplete",
        "bench_not_run": "GPU test failed",
        "job_failure_hold": "Rentals failed",
        "identity_hold": "Held for review",
        "admin_hold": "Held by Xcelsior",
        "fingerprint_drift": "Hardware changed",
        "offline": "GPU offline",
        "credentials_refused": "Key refused",
        "gpu_lost": "GPU not found",
        "paused": "Paused",
        "not_admitted": "Not admitted",
        "never_verified": "First check",
        "checking": "Checking",
        "check_deferred": "Check waiting",
        "gpus_busy": "GPU busy",
        "agent_update_available": "Update ready",
        "upgrade_failed": "Update failed",
        "verification_overdue": "Check overdue",
        "install_platform": "Unsupported system",
        "install_dependencies": "Missing program",
        "install_nvidia_driver": "No NVIDIA driver",
        "install_docker": "Docker not ready",
        "install_nvidia_runtime": "Toolkit missing",
        "install_network": "Can't reach us",
        "install_signature": "Download failed",
        "install_credentials": "No key",
        "install_enroll": "Couldn't join",
        "install_service": "Worker won't start",
        "install_no_heartbeat": "No check-in",
        "install_step_failed": "Install stopped",
        "rental_failed_renter": "Renter's error",
        "rental_failed_host": "Rental failed",
        "host_sleeps": "Went to sleep",
        "disk_low": "Disk nearly full",
        "docker_down": "Docker stopped",
        "clock_skew": "Clock is off",
        "driver_mismatch": "Driver needs a restart",
        "gpu_fell_off_bus": "GPU off the bus",
        "gpu_memory_errors": "GPU memory errors",
        "gpu_needs_reset": "GPU needs a reset",
        "thermal_power": "Short of power",
        "gpu_unstable_under_load": "Failed under load",
    },
    "fr": {
        "gpu_identity": "GPU différent",
        "cuda_readiness": "GPU trop ancien",
        "pcie_bandwidth": "PCIe lent",
        "thermal_stability": "GPU trop chaud",
        "network_quality": "Internet trop lent",
        "network_ping_missing": "Ping absent",
        "network_ping_blocked": "Ping bloqué",
        "network_download_refused": "Test de vitesse refusé",
        "allocatable_vram": "Mémoire occupée",
        "security_posture": "Mise à jour sécurité",
        "not_measured": "Vérification incomplète",
        "bench_not_run": "Test GPU impossible",
        "job_failure_hold": "Locations échouées",
        "identity_hold": "En examen",
        "admin_hold": "Retenu",
        "fingerprint_drift": "Matériel changé",
        "offline": "GPU hors ligne",
        "credentials_refused": "Clé refusée",
        "gpu_lost": "GPU introuvable",
        "paused": "En pause",
        "not_admitted": "Non admise",
        "never_verified": "Première vérification",
        "checking": "Vérification",
        "check_deferred": "Vérification en attente",
        "gpus_busy": "GPU occupé",
        "agent_update_available": "Mise à jour prête",
        "upgrade_failed": "Mise à jour échouée",
        "verification_overdue": "Vérification en retard",
        "install_platform": "Système non compatible",
        "install_dependencies": "Programme manquant",
        "install_nvidia_driver": "Pas de pilote NVIDIA",
        "install_docker": "Docker pas prêt",
        "install_nvidia_runtime": "Boîte à outils manquante",
        "install_network": "Xcelsior injoignable",
        "install_signature": "Téléchargement échoué",
        "install_credentials": "Aucune clé",
        "install_enroll": "Ajout impossible",
        "install_service": "Worker arrêté",
        "install_no_heartbeat": "Aucun signal",
        "install_step_failed": "Installation arrêtée",
        "rental_failed_renter": "Erreur du locataire",
        "rental_failed_host": "Location échouée",
        "host_sleeps": "Mise en veille",
        "disk_low": "Disque presque plein",
        "docker_down": "Docker arrêté",
        "clock_skew": "Horloge décalée",
        "driver_mismatch": "Pilote à recharger",
        "gpu_fell_off_bus": "GPU hors du bus",
        "gpu_memory_errors": "Erreurs mémoire GPU",
        "gpu_needs_reset": "GPU à réinitialiser",
        "thermal_power": "Alimentation insuffisante",
        "gpu_unstable_under_load": "Échec en charge",
    },
}

#: Short tips the panel shows beside a machine, in this order.
TIPS: dict[str, tuple[str, ...]] = {
    "en": (
        "A wired Ethernet connection passes the network test far more reliably than Wi-Fi.",
        "Pause new rentals before you game or train on the same GPU; running rentals finish.",
        "Uptime raises your score, and a higher score ranks your machine higher in search, so "
        "it wins more rentals.",
        "Big downloads on the same connection during a check are the most common reason a "
        "home machine fails the network test.",
        "Keep the worker up to date: each release fixes problems hosts reported.",
    ),
    "fr": (
        "Une connexion Ethernet filaire réussit le test réseau bien plus souvent que le Wi-Fi.",
        "Mettez les nouvelles locations en pause avant de jouer ou d'entraîner un modèle sur le "
        "même GPU; les locations en cours se terminent.",
        "La disponibilité fait monter votre score, et un meilleur score classe votre machine plus "
        "haut dans la recherche : elle remporte plus de locations.",
        "Les gros téléchargements sur la même connexion pendant une vérification sont la cause "
        "la plus fréquente d'échec du test réseau sur une machine à domicile.",
        "Gardez le worker à jour : chaque version corrige des problèmes signalés par des hôtes.",
    ),
}


class _Facts(dict):
    def __missing__(self, key: str) -> str:
        return ""


def lang_of(value: Any) -> str:
    """``en`` or ``fr`` from a locale such as ``fr-CA``, else ``en``."""
    text = str(value or "").strip().lower()[:2]
    return text if text in LANGS else "en"


_EMPTY_PARENS = re.compile(r"\s*\(\s*\)")
_SPACE_BEFORE_STOP = re.compile(r"\s+([.,;](?:\s|$))")


def _fmt(text: str, facts: Mapping[str, Any]) -> str:
    """The copy with its facts; a fact that is missing leaves no "()" or " ." behind."""
    filled = text.format_map(_Facts({k: "" if v is None else v for k, v in facts.items()}))
    filled = _EMPTY_PARENS.sub("", filled)
    filled = " ".join(filled.split())
    return _SPACE_BEFORE_STOP.sub(r"\1", filled).strip()


def describe(code: str, lang: str = "en", **facts: Any) -> dict[str, Any]:
    """One issue, ready to show: the four answers, whose move it is and the button.

    Raises KeyError for an unknown code: an issue nobody wrote copy for must
    fail a test, not reach a host as a blank card.
    """
    kind = KINDS[code]
    lang = lang_of(lang)
    copy = COPY[lang][code]
    layer = kind.layer or facts.get("layer_code")
    shown_facts = dict(facts)
    if layer and "layer" not in shown_facts:
        shown_facts["layer"] = LAYER_NAMES[lang].get(str(layer), str(layer))
    return {
        "code": code,
        "layer": layer,
        "who": kind.who,
        "who_label": WHO_LABELS[lang][kind.who],
        "fix_on": kind.fix_on,
        "action": kind.action,
        "action_label": ACTION_LABELS[lang][kind.action],
        "severity": kind.severity,
        "title": _fmt(copy["title"], shown_facts),
        "short": SHORT[lang][code],
        "plain": _fmt(copy["plain"], shown_facts),
        "steps": [_fmt(step, shown_facts) for step in copy["steps"]],
        "facts": _fact_rows(lang, facts),
        "commands": list(kind.commands),
        "docs_url": f"{DOCS_URL}#{anchor(code)}",
        "support_email": SUPPORT_EMAIL,
    }


#: The facts about one machine that are shown beside the copy, not inside it,
#: so the same sentence is true on the help page and on a host's panel.
FACT_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "measured": "Measured",
        "required": "Needed",
        "version": "Running",
        "latest": "Latest",
        "step": "Step",
        "details": "Details",
    },
    "fr": {
        "measured": "Mesuré",
        "required": "Requis",
        "version": "En service",
        "latest": "Dernière version",
        "step": "Étape",
        "details": "Détails",
    },
}


def _fact_rows(lang: str, facts: Mapping[str, Any]) -> list[dict[str, str]]:
    rows = []
    for key, label in FACT_LABELS[lang].items():
        value = facts.get(key)
        text = " ".join(str(value).split()) if value is not None else ""
        if text and text != "?":
            rows.append({"key": key, "label": label, "value": text})
    return rows


#: The facts a description reads when it is not about one machine (the help
#: page): words that keep each sentence true for every host.
GENERIC_FACTS: dict[str, dict[str, str]] = {
    "en": {"minutes": "several", "age": "more than a day"},
    "fr": {"minutes": "plusieurs", "age": "plus d'un jour"},
}


def describe_generic(code: str, lang: str = "en") -> dict[str, Any]:
    """An issue as the help page shows it, true for any machine."""
    from verification import VERIFICATION_THRESHOLDS

    lang = lang_of(lang)
    facts: dict[str, Any] = dict(GENERIC_FACTS[lang])
    facts["count"] = VERIFICATION_THRESHOLDS["job_failure_threshold"]
    return describe(code, lang, **facts)


def anchor(code: str) -> str:
    """The heading id of the issue's section on the help page."""
    return "issue-" + code.replace("_", "-")


def text_summary(issue: Mapping[str, Any]) -> str:
    """The issue as plain text: a log line, a notice body, a terminal message."""
    lines = [f"{issue['title']}. {issue['plain']}"]
    for fact in issue.get("facts") or ():
        lines.append(f"  {fact['label']}: {fact['value']}")
    for n, step in enumerate(issue.get("steps") or (), start=1):
        lines.append(f"  {n}. {step}")
    for command in issue.get("commands") or ():
        lines.append(f"     $ {command}")
    lines.append(f"  More: {issue['docs_url']}")
    return "\n".join(lines)
