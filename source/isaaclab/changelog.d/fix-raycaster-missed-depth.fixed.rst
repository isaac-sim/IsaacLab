* Fixed image-plane depth for missed rays to remain infinite before applying the configured clipping policy.
* Fixed OVPhysX and Newton ray-caster mount tracking to use frame views with borrowed Warp transforms.
* Fixed camera pose reads to preserve frame-view strides, keeping cloned cameras aligned with their mounts.
