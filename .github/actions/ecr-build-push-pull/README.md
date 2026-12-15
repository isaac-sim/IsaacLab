# ecr-build-push-pull

Builds a Docker image and pushes it to ECR, or pulls it if the tag already exists.
The dependency cache key includes the base digest, platform, installation scripts and manifests.

## Usage

```yaml
- uses: ./.github/actions/ecr-build-push-pull
  with:
    image-tag: ${{ env.DOCKER_IMAGE_TAG }}
    # Override the default Ubuntu base for a job that needs CUDA build tools.
    base-image: nvidia/cuda
    base-tag: 13.0.3-devel-ubuntu24.04
```

On a cache miss, `docker-build/prepare.sh` installs the locked environment in a disposable
container. It checks the runtime user and Python imports before tagging the snapshot for reuse.

## ECR URL resolution order

1. `ecr-url` input
2. `ECR_CACHE_URL` environment variable on the runner
3. SSM parameter `/github-runner/<instance-id>/ecr-cache-url`
4. If none resolve, ECR is skipped and the image is built locally
