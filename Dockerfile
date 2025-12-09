FROM python:3.11

WORKDIR /usr/app

RUN pip install poetry

COPY . .

RUN poetry install

ENTRYPOINT ["poetry", "run", "bash", "run_ice.sh"]