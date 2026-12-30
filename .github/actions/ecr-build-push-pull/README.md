# ecr-build-push-pull

Each commit gets an image tag. If the install inputs, base image digest and target platform
match a cached dependency image, ECR aliases the manifest without transferring any layers.
On a miss, the runner builds directly in its local Docker store and pushes both tags.

Without ECR the same dependency tag is reused in the local Docker store. Set
`pull-on-deps-hit` when the job runs the image. Publishers only need the remote tag.

## Usage

```yaml
- uses: ./.github/actions/ecr-build-push-pull
  with:
    image-tag: ${{ env.DOCKER_IMAGE_TAG }}
    isaacsim-base-image: nvcr.io/nvidia/base/ubuntu
    isaacsim-version: 24.04
    dockerfile-path: docker/Dockerfile.base
    ecr-url: (optional, complete url for ECR storage)
```

## ECR URL resolution order

1. `ecr-url` input
2. `ECR_CACHE_URL` environment variable on the runner
3. SSM parameter `/github-runner/<instance-id>/ecr-cache-url`
4. If none resolve, ECR is skipped and the image is built locally
