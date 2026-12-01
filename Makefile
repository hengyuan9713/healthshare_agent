FHIR_ENV_FILE ?= .env
FHIR_COMPOSE = docker compose --env-file $(FHIR_ENV_FILE) --project-name healthrag-fhir-sandbox -f infra/compose.yaml
MONGO_ENV_FILE ?= .env.mongo
MONGO_COMPOSE = docker compose --env-file $(MONGO_ENV_FILE) --project-name healthrag-synthea-mongo -f infra/mongo-compose.yaml
SYNTHEA_COUNT ?= 20
SYNTHEA_SEED ?= 27001
SYNTHEA_REFERENCE_DATE ?= 2025-01-01
SYNTHEA_RUN_DIR ?= data/synthea/runs/synthea-v4.0.0-seed$(SYNTHEA_SEED)-date$(subst -,,$(SYNTHEA_REFERENCE_DATE))-count$(SYNTHEA_COUNT)
MONGO_DATABASE ?= healthrag_synthea

.PHONY: fhir-up fhir-down fhir-seed fhir-verify fhir-reset synthea-image synthea-generate mongo-up mongo-down mongo-import mongo-reset

fhir-up:
	@test -f "$(FHIR_ENV_FILE)" || { echo "Create $(FHIR_ENV_FILE) from .env.example and set FHIR_SANDBOX_POSTGRES_PASSWORD." >&2; exit 2; }
	python -m healthshare_rag.fhir_sandbox --env-file "$(FHIR_ENV_FILE)" check-config
	$(FHIR_COMPOSE) up -d --wait

fhir-down:
	$(FHIR_COMPOSE) down

fhir-seed:
	python -m healthshare_rag.fhir_sandbox --env-file "$(FHIR_ENV_FILE)" seed

fhir-verify:
	python -m healthshare_rag.fhir_sandbox --env-file "$(FHIR_ENV_FILE)" verify

synthea-image:
	docker build --pull -t healthrag-synthea:4.0.0 -f infra/synthea/Dockerfile infra/synthea

synthea-generate: synthea-image
	python -m healthshare_rag.synthea generate --count "$(SYNTHEA_COUNT)" --seed "$(SYNTHEA_SEED)" --reference-date "$(SYNTHEA_REFERENCE_DATE)" --run-dir "$(SYNTHEA_RUN_DIR)"

mongo-up:
	@test -f "$(MONGO_ENV_FILE)" || { echo "Copy .env.mongo.example to .env.mongo and set a local Mongo password." >&2; exit 2; }
	python -m healthshare_rag.synthea check-mongo-config --env-file "$(MONGO_ENV_FILE)"
	$(MONGO_COMPOSE) up -d --wait

mongo-down:
	$(MONGO_COMPOSE) down

mongo-import: mongo-up
	python -m healthshare_rag.synthea import-mongo --env-file "$(MONGO_ENV_FILE)" --database "$(MONGO_DATABASE)" --run-dir "$(SYNTHEA_RUN_DIR)"

mongo-reset:
	@test "$$CONFIRM_MONGO_RESET" = DELETE || { echo "Refusing reset. Set CONFIRM_MONGO_RESET=DELETE to remove only the Synthea Mongo volume." >&2; exit 2; }
	$(MONGO_COMPOSE) down
	docker volume rm healthrag-synthea-mongodb-data

fhir-reset:
	@test "$${CONFIRM_FHIR_RESET:-}" = DELETE || { echo "Refusing reset. Set CONFIRM_FHIR_RESET=DELETE to remove only the HealthRAG sandbox PostgreSQL volume." >&2; exit 2; }
	$(FHIR_COMPOSE) down
	docker volume rm healthrag-fhir-sandbox-postgres-data
