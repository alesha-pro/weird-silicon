# 08-kube-cel-net

**A trained neural network compiled into a single 21.2 KB native Kubernetes `ValidatingAdmissionPolicy` YAML. Zero inference Pods, zero webhooks, zero sidecars, zero containers - `kube-apiserver` runs the entire forward pass natively in CEL int64 math in 2.47 ms.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![Policy YAML](https://img.shields.io/badge/brain.yaml-21.2%20KB%20%7C%2065%20CEL%20vars-4ade80?style=flat-square)](#how-it-works)
[![Held-out Test](https://img.shields.io/badge/Macro--F1-0.9547%20%7C%20AUROC%200.9861-a78bfa?style=flat-square)](#held-out-evaluation-186-unseen-pods)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-ef4444?style=flat-square)](../LICENSE)

---

## How It Works

Normally, running ML inside Kubernetes admission control requires deploying a webhook service, container images, TLS certificates, a network hop, and an inference runtime. **KUBE-CEL-NET** deletes all of that.

A trained `51 -> 12 (ReLU) -> 1` multi-layer perceptron is quantized to signed `int64` weights (`W1, b1, W2` scaled by `128`, output bias `b2` scaled by `16,384`) and lowered directly into Kubernetes's built-in **Common Expression Language (CEL)** compiler inside a single `admissionregistration.k8s.io/v1` manifest ([`brain.yaml`](brain.yaml), `21,162` bytes):

- **Layer 0 (`cs`, `f0..f50`):** 51 binary predicates extracted directly from `object.spec` (containers + `initContainers`, security contexts, UIDs, capabilities, seccomp/AppArmor, `hostPath`/socket mounts, env secret refs, ports, resource requests/limits, image tags and pull policies).
- **Layer 1 (`z0..z11`):** 12 integer dot products over `variables.f0..f50`.
- **Layer 2 (`score`):** 12 inline CEL ternary ReLUs (`variables.z0 > 0 ? variables.z0 * (676) : 0`) summed with the output bias.
- **Decision (`validations[0]`):** `variables.score < 4616`. Any Pod with `score >= 4616` is rejected inline by `kube-apiserver` with `KUBE-CEL-NET score=<int64>` before it ever reaches etcd or a scheduler.

No CRDs, no external webhooks, no inference Pods, and no custom CEL budget flags.

---

## Quick Start (3 Commands on Any Kubernetes 1.30+ Cluster)

Works on `k3s`, `kind`, `minikube`, Docker Desktop, EKS, GKE, or AKS with stock `ValidatingAdmissionPolicy` (`admissionregistration.k8s.io/v1`):

```bash
# 1. Create the scoped demo namespace and load the 21.2 KB neural network into kube-apiserver
kubectl create namespace kube-cel-net
kubectl apply -f 08-kube-cel-net/brain.yaml

# 2. Test a hardened Pod (ALLOWED) vs a privileged escape Pod (DENIED) vs a subtle non-privileged Pod (DENIED)
kubectl apply -n kube-cel-net --dry-run=server -f 08-kube-cel-net/examples/pod-safe.yaml
kubectl apply -n kube-cel-net --dry-run=server -f 08-kube-cel-net/examples/pod-risky.yaml
kubectl apply -n kube-cel-net --dry-run=server -f 08-kube-cel-net/examples/pod-subtle-risky.yaml
```

Example live API output:

```text
validatingadmissionpolicy.admissionregistration.k8s.io/kube-cel-net created
validatingadmissionpolicybinding.admissionregistration.k8s.io/kube-cel-net created

pod/safe-demo created (server dry run)

Error from server (Forbidden): error when creating "08-kube-cel-net/examples/pod-risky.yaml": pods "risky-demo" is forbidden: ValidatingAdmissionPolicy 'kube-cel-net' with binding 'kube-cel-net' denied request: KUBE-CEL-NET score=804311

Error from server (Forbidden): error when creating "08-kube-cel-net/examples/pod-subtle-risky.yaml": pods "subtle-risky-demo" is forbidden: ValidatingAdmissionPolicy 'kube-cel-net' with binding 'kube-cel-net' denied request: KUBE-CEL-NET score=411854
```

Clean up when done:

```bash
kubectl delete -f 08-kube-cel-net/brain.yaml
kubectl delete namespace kube-cel-net
```

### Instant Local Verification (No Kubernetes Cluster Required, Python 3 Stdlib Only)

Audit `brain.yaml` (65 CEL variables, 51/51 predicates, 12/12 hidden layers bit-exact against `weights.json`) and score the example Pods + 12 cluster fixtures locally with zero dependencies:

```bash
python3 08-kube-cel-net/verify_local.py
```

You can also score any of your own Pod manifests offline:

```bash
python3 08-kube-cel-net/verify_local.py --pod path/to/your-pod.yaml
```

Or run the full live 12-Pod create/deny cluster smoke test (automatically creates and deletes the `kube-cel-net` namespace and policy):

```bash
./08-kube-cel-net/demo.sh
```

---

## Held-Out Evaluation (186 Unseen Pods)

The model was trained on normalized PodSpecs extracted from **12 public Apache-2.0 Kubernetes repositories** (`helm/charts`, `kyverno/policies`, `istio/istio`, `bitnami/charts`, `argoproj/argo-cd`, `prometheus-community/helm-charts`, `grafana/helm-charts`, `kubernetes/examples`, `kyverno/kyverno`, `GoogleContainerTools/skaffold`, `kubernetes-sigs/kustomize`, `open-telemetry/opentelemetry-helm-charts`; exact pinned commits and SHA-256 digests in [`sources.lock.json`](sources.lock.json)).

From `6,521` parsed workload templates, deduplicating normalized PodSpecs and feature vectors yielded `897` globally unique feature vectors across `290` template families, split by family with zero feature or family overlap: `585` train (`165` groups), `126` validation (`55` groups), and `186` held-out test (`70` groups, including all of `istio/istio`).

Labels represent a multi-signal KubeLinter v0.8.3 priority triage rubric (combining host exposure + identity + containment findings, or `:latest`/env-secret supply-chain findings + non-root + writable rootfs findings):

| Model / Baseline (186 Held-Out Unseen Pods) | Macro-F1 | AUROC | FPR | TPR | TPR @ FPR <= 5% | FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| **KUBE-CEL-NET (`51->12->1` int64 MLP in CEL)** | **`0.9547`** | **`0.9861`** | **`3.51%`** | **`94.44%`** | **`94.44%`** | **`4 / 4`** |
| Best L2 Logistic Regression (`C=30`) | `0.9189` | `0.9758` | `2.63%` | `84.72%` | `91.67%` | `3 / 11` |
| Best single feature (`imagePullPolicy == Always`) | `0.7097` | `0.7025` | `12.28%` | `52.78%` | `0.00%` | `14 / 34` |
| Kubernetes PSS `baseline` (live enforce) | `0.6469` | `0.6462` | `9.65%` | `38.89%` | `0.00%` | `11 / 44` |
| Scrambled weights control | `0.5517` | `0.6976` | `64.91%` | `88.89%` | `20.83%` | `74 / 8` |
| Hand rule (`privileged OR hostPID`) | `0.4368` | `0.5128` | `4.39%` | `6.94%` | `6.94%` | `5 / 67` |
| Kubernetes PSS `restricted` (live enforce) | `0.4045` | `0.5614` | `87.72%` | `100.00%` | `0.00%` | `100 / 0` |
| Permuted features control | `0.3853` | `0.3183` | `64.04%` | `43.06%` | `1.39%` | `73 / 41` |

- **Non-linear gain over linear models:** KUBE-CEL-NET beats the best L2 logistic regression by **`+0.0358` Macro-F1** (95% group bootstrap CI `[+0.0121, +0.0731]` across 2,000 resamples), cutting missed risky Pods from `11` down to `4` at the cost of `1` extra false positive (`3` -> `4`).
- **Why `examples/pod-subtle-risky.yaml` matters:** A non-privileged Pod using `:latest` plus a secret in `env` without `runAsNonRoot` or `readOnlyRootFilesystem` passes Kubernetes Pod Security Standards `baseline` untouched, while KUBE-CEL-NET flags the combined signal (`score = 411854 >= 4616`).

---

## Live `kube-apiserver` Parity, CEL Cost & Latency

Verified live on stock **K3s `v1.37.4+k3s1`** with default flags:

- **Exact server parity:** **`186 / 186`** held-out `kubectl apply --dry-run=server` decisions matched (`72` denied, `0` decision errors, `0` int64 score mismatches via temporary read-back probe, `0` CEL budget errors), plus **`12 / 12`** real unschedulable Pod `CREATE` fixtures (`6` admitted, `6` denied, `0` errors).
- **CEL runtime cost (`cel-go v0.29.2`, `OptTrackCost`):** min `2,473`, median **`2,671`**, p95 `3,139`, max **`3,825`** (`0 / 186` score mismatches) - under `0.4%` of Kubernetes's `1,000,000` per-policy CEL runtime cost budget.
- **Admission latency** (8 interleaved paired A/B blocks x 64 accepted dry-run `CREATE`s per block, isolated single-request `kube-apiserver` `/metrics` histogram deltas):

| Metric (`ms`, p50 / p95 / p99) | Without `brain.yaml` | With `KUBE-CEL-NET` | Median Overhead |
|---|---:|---:|---:|
| **`ValidatingAdmissionPolicy` controller** | `0.013 / 0.024 / 0.036` | **`2.474 / 2.783 / 3.258`** | **`+2.461 ms`** |
| **Total server admission (`admit + validate`)** | `0.226 / 0.266 / 0.310` | **`2.696 / 3.043 / 4.566`** | **`+2.470 ms`** |
| Client RTT (via local `kubectl proxy`) | `9.012 / 30.923 / 62.973` | `11.866 / 13.170 / 14.986` | `+2.854 ms` |

- **Local CPU compile speed:** training on CPU takes `31.8 ms`, compiling `weights.json` to `brain.yaml` takes `11.4 ms`, peak RSS `150.6 MiB`.

---

## Recompiling & Retraining

### Recompile `brain.yaml` from `weights.json`

Customize the target namespace or policy name and regenerate `brain.yaml` in ~11 ms (`pyyaml` required):

```bash
cd 08-kube-cel-net
python3 compile_cel.py --namespace kube-cel-net --policy-name kube-cel-net --output brain.yaml
```

### Full From-Scratch Dataset + Training Reproduction

Requires Python 3.12+ (`numpy`, `scipy`, `scikit-learn`, `pyyaml`, `threadpoolctl`), `helm`, `gh`, `go`, `kubectl`, and [StackRox KubeLinter v0.8.3](https://github.com/stackrox/kube-linter/releases/tag/v0.8.3):

```bash
cd 08-kube-cel-net
T=$(mktemp -d)
python3 sources.py "$T/raw"
python3 corpus.py "$T" "$(command -v helm)" /path/to/kube-linter
python3 lab.py "$T"                       # optional: --context <ctx> --server https://127.0.0.1:6443
python3 train.py protocol "$T"
python3 train.py select "$T"
python3 train.py final "$T"
python3 compile_cel.py
python3 verify_k3s.py "$T"
python3 bench_latency.py "$T"
python3 compile_cel.py --cel-input "$T" | go run .
```

---

## Honest Limits

- **Configuration triage, not a malware detector or PSS replacement:** KUBE-CEL-NET prioritizes multi-signal PodSpec misconfigurations learned from KubeLinter findings. It does not inspect container images or runtime behavior, and it is not a replacement for Kubernetes Pod Security Standards or a full static scanner.
- **Scoped to `CREATE` on `pods` in one namespace:** By default `brain.yaml` only matches `CREATE` operations on `v1/Pod` objects in namespace `kube-cel-net`. `UPDATE`, `ephemeralContainers`, and other namespaces are outside its `matchConstraints` unless you adjust them in `compile_cel.py`.
- **Public chart/example corpus:** The 12-repo benchmark mixes Helm charts, Kyverno policy fixtures, and example manifests rather than private production cluster traffic.

---

## Files

- [`brain.yaml`](brain.yaml) - `21,162 B` (`21.2 KB`) self-contained `ValidatingAdmissionPolicy` + `ValidatingAdmissionPolicyBinding` (SHA-256 `b5e2da5e562649bea401e7c9df4b94f46e2c1a2246d90255e1886810263e14a3`)
- [`examples/`](examples/) - ready-to-apply sample Pods: [`pod-safe.yaml`](examples/pod-safe.yaml), [`pod-risky.yaml`](examples/pod-risky.yaml), and [`pod-subtle-risky.yaml`](examples/pod-subtle-risky.yaml)
- [`verify_local.py`](verify_local.py) - zero-dependency Python 3 stdlib auditor & offline evaluator for `brain.yaml`, examples, and custom Pods
- [`weights.json`](weights.json) - quantized signed `int64` MLP weights and decision threshold (`4616`)
- [`features.py`](features.py) - 51 binary PodSpec predicates alongside their exact CEL lowerings
- [`compile_cel.py`](compile_cel.py) - lowers `weights.json` + `features.py` into `brain.yaml`
- [`demo.sh`](demo.sh), [`verify_k3s.py`](verify_k3s.py), [`bench_latency.py`](bench_latency.py), [`lab.py`](lab.py) - live Kubernetes admission parity & `/metrics` latency benchmark harness
- [`cost.go`](cost.go), [`go.mod`](go.mod), [`go.sum`](go.sum) - offline `cel-go v0.29.2` evaluator & `OptTrackCost` checker
- [`sources.py`](sources.py), [`sources.lock.json`](sources.lock.json), [`corpus.py`](corpus.py), [`train.py`](train.py) - full reproducible data collection, KubeLinter labeling, and training pipeline
- [`metrics.json`](metrics.json) - verified held-out, parity, CEL cost, and latency benchmark results

## License

License: **MITNC-1.0** (MIT + NO CLAUDE License). See the repository root [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE). All third-party Kubernetes manifest sources listed in [`sources.lock.json`](sources.lock.json) remain under their original Apache-2.0 licenses; no upstream archives or binaries are redistributed here.
