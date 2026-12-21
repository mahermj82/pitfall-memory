# Example: deploy on a kind cluster (Podman provider)

This is the setup of the author's lab, tested end to end: LiteLLM in namespace
`ia-gateway`, Ollama in `ia-serving` with `bge-m3` for embeddings, a kind node
named `plateforme-ia-control-plane`. **Adapt the namespaces, the Ollama address,
the model names and the passwords to your cluster** before applying anything.

Assumes LiteLLM runs in namespace `ia-gateway`, Ollama in `ia-serving`,
and the kind node container is `plateforme-ia-control-plane`.
Run from the project root, in a shell where `kubectl` and `podman` work.

One image serves both pods: your LiteLLM image + pitfall-memory. The LiteLLM
pod runs the proxy with the hook; the `pitfall-api` pod runs the vote API.

```bash
# 0. Ollama must be running, with an embedding model (here bge-m3)
kubectl scale deploy/ollama -n ia-serving --replicas=1
kubectl exec -n ia-serving deploy/ollama -- ollama list

# 1. Build: start from the ORIGINAL LiteLLM image (not one already patched)
podman build -f docker/Containerfile.litellm \
  --build-arg LITELLM_IMAGE=ghcr.io/berriai/litellm:main-stable \
  -t localhost/litellm-pitfall:0.4.0 .

# 2. Load it into the kind node (no registry needed)
podman save localhost/litellm-pitfall:0.4.0 | \
  podman exec -i plateforme-ia-control-plane ctr -n k8s.io images import -

# 3. Database (pgvector), config and vote API. Measure the thresholds (see README).
kubectl apply -f examples/kind/pitfall.yaml
kubectl rollout status deploy/pitfall-api -n ia-gateway

# 4. Back up, then plug the hook into LiteLLM
kubectl get deploy litellm -n ia-gateway -o yaml > ~/backup-litellm-deploy.yaml
kubectl get configmap litellm-config -n ia-gateway -o yaml > ~/backup-litellm-config.yaml

kubectl get configmap litellm-config -n ia-gateway -o jsonpath='{.data.config\.yaml}' > /tmp/config.yaml
#    add under litellm_settings:   callbacks: pitfall_memory.litellm_hook.handler
#    (if callbacks is already a list, add the name to it)
kubectl create configmap litellm-config -n ia-gateway --from-file=config.yaml=/tmp/config.yaml \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl set image deploy/litellm -n ia-gateway litellm=localhost/litellm-pitfall:0.4.0
kubectl set env deploy/litellm -n ia-gateway --from=configmap/pitfall-config   # re-run after each ConfigMap change
kubectl set env deploy/litellm -n ia-gateway --from=secret/pitfall-secrets
kubectl rollout status deploy/litellm -n ia-gateway
curl -s localhost:4000/health/liveliness   # wait until it answers

# 5. Try it
kubectl port-forward -n ia-gateway svc/pitfall-api 8001:8001 > /dev/null 2>&1 &
LITELLM_MASTER_KEY=... PITFALL_API_KEY=change-me-too MODEL=slm ./examples/demo.sh
```

Roll back:
```bash
kubectl apply -f ~/backup-litellm-config.yaml
kubectl apply -f ~/backup-litellm-deploy.yaml
```

Reset the memory (POC only):
```bash
kubectl exec -n ia-gateway pitfall-postgres-0 -- psql -U pitfall -c "delete from pitfall_answers;"
```
