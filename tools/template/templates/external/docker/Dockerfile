ARG ISAACLAB_BASE_IMAGE_ARG

# we use the basic isaaclab image as the base
FROM ${ISAACLAB_BASE_IMAGE_ARG} AS base

ARG DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH_ARG
ENV DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH=${DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH_ARG}

# Copy the extension and its launch scripts.
COPY --chown=isaaclab:isaaclab LICENSE README.md ${DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH}/
COPY --chown=isaaclab:isaaclab scripts/ ${DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH}/scripts/
COPY --chown=isaaclab:isaaclab source/ ${DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH}/source/

# # Install whatever you need as additional dependencies.
RUN uv pip install --python ${VIRTUAL_ENV}/bin/python -e ${DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH}/source/{{ name }}

# make working directory as the Isaac Lab directory
# this is the default directory when the container is run
WORKDIR ${DOCKER_ISAACLAB_EXTENSION_TEMPLATE_PATH}
