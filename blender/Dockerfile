FROM meshupio/blender-python:latest
# BLENDER BINARY TOO OLD, WHERE DO I GET A NEW AAAA
# Maybe use gpu version instead, test performance. (comment for the nytimes image)

WORKDIR /app/
COPY . .

#RUN set -xe \
#    && apt-get update \
#    && apt-get install -y python3-pip
#RUN apt-get install -y python3-pip
#RUN pip install --upgrade pip
RUN /root/bpython-virtualenv/bin/pip install numpy
RUN /root/bpython-virtualenv/bin/pip install scipy
RUN /root/bpython-virtualenv/bin/pip install matplotlib