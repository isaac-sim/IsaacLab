# ecr-build-push-pull

Makes an image tag exist in ECR, cheapest path first:

1. **Commit tag exists**: nothing to do.
2. **Deps cache hit**: an image built from the same install inputs (`deps-<hash>`, see
   `_lib/compute-deps-hash`) is aliased to the commit tag registry-side. Nothing is downloaded.
   Test jobs bind-mount the checkout over the image's source, so the source baked into that
   older image never runs.
3. **Miss**: BuildKit builds the image and pushes it straight to ECR under the commit and deps
   tags, as zstd layers. ECR also holds the BuildKit layer cache (`cache-tag`).

```yaml
- uses: ./.github/actions/ecr-build-push-pull
  with:
    image-tag: ${{ env.DOCKER_IMAGE_TAG }}
    isaacsim-base-image: nvcr.io/nvidia/isaac-sim
    isaacsim-version: 6.2.0
    dockerfile-path: docker/Dockerfile.base
    cache-tag: cache-base
    verify-target: verify   # optional
    pull: 'true'            # optional
```

## Pulling

Jobs that `docker run` the image pass `pull: 'true'`. The ECR login is removed when the action
ends, so later steps cannot pull it themselves. Build-only jobs leave `pull` unset: a cold pull of
the Isaac Sim based images takes minutes.

## Verifying before publishing

`verify-target` names a Dockerfile stage that asserts invariants inside the image (for
`Dockerfile.base`, the `verify` stage runs `docker/test/test_image_invariants.py`). It is built
before the push, so an image that fails it is never published, and a later deps-cache hit can only
ever serve a verified image.

## ECR URL resolution order

1. `ecr-url` input
2. `ECR_CACHE_URL` environment variable on the runner
3. SSM parameter `/github-runner/<instance-id>/ecr-cache-url`
4. If none resolve, the image is built in the local Docker store with `docker-build`
