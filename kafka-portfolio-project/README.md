# Kafka Portfolio Project
### Arbeitsagentur für Arbeit – Softwareentwicklung Portfolio Demo

> **Tech stack:** Java 21 · Spring Boot 3 · Apache Kafka · REST / OpenAPI · Pact (Contract Testing) · Angular 17 / TypeScript · Kibana · Grafana · Prometheus · GitHub Actions CI/CD

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Docker Compose Stack                         │
│                                                                     │
│  ┌──────────────┐   REST /api/v1   ┌──────────────────────────┐    │
│  │  Angular UI  │ ───────────────► │   Order Service          │    │
│  │  (Port 4200) │                  │   (Spring Boot, Port 8080)│    │
│  └──────────────┘                  │                          │    │
│                                    │  ┌──────────┐            │    │
│                                    │  │ Producer │──► Kafka   │    │
│                                    │  │ Consumer │◄── Kafka   │    │
│                                    │  └──────────┘            │    │
│                                    └──────────────────────────┘    │
│                                              │ metrics             │
│  ┌──────────────┐   ┌──────────┐   ┌────────▼──────┐              │
│  │    Kibana    │   │ Grafana  │   │  Prometheus   │              │
│  │  (Port 5601) │   │(Port 3000│   │  (Port 9191)  │              │
│  └──────┬───────┘   └────┬─────┘   └───────────────┘              │
│         │                │                                          │
│  ┌──────▼───────┐  ┌─────▼──────┐                                  │
│  │Elasticsearch │  │  Grafana   │                                  │
│  │  (Port 9200) │  │ Dashboards │                                  │
│  └─────▲────────┘  └────────────┘                                  │
│         │                                                           │
│  ┌──────┴───────┐                                                   │
│  │   Logstash   │◄── JSON logs from order-service (TCP 5044)       │
│  │  (Port 5044) │                                                   │
│  └──────────────┘                                                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
kafka-portfolio-project/
├── backend/
│   └── order-service/          # Spring Boot 3 / Java 21
│       ├── src/main/java/de/arbeitsagentur/order/
│       │   ├── controller/     # REST endpoints (OrderController, GlobalExceptionHandler)
│       │   ├── kafka/          # OrderProducer, OrderConsumer
│       │   ├── model/          # Order, OrderStatus, CreateOrderRequest
│       │   ├── service/        # OrderService (business logic)
│       │   └── config/         # KafkaConfig (producer/consumer/topic)
│       ├── src/test/
│       │   ├── pact/           # Pact consumer contract test
│       │   └── unit/           # JUnit 5 unit tests (OrderServiceTest)
│       ├── Dockerfile
│       └── pom.xml
├── frontend/
│   └── src/app/
│       ├── components/         # OrderListComponent, OrderFormComponent
│       ├── services/           # OrderService (HTTP client)
│       ├── models/             # TypeScript interfaces
│       └── environments/       # dev / prod config
├── docker/
│   └── logstash/pipeline/      # Logstash pipeline config (TCP → Elasticsearch)
├── monitoring/
│   ├── prometheus/             # prometheus.yml (scrape order-service + kafka)
│   └── grafana/
│       ├── provisioning/       # Auto-provisioned Prometheus datasource + dashboards
│       └── dashboards/         # order-service.json (publish rate, consume rate, JVM)
├── .github/workflows/
│   ├── ci.yml                  # Build · Unit Tests · Pact Consumer Tests · Docker
│   └── cd.yml                  # SSH Deploy on successful CI
└── docker-compose.yml          # Full stack (10 services)
```

---

## Quick Start

### Prerequisites
- Docker ≥ 24 with Docker Compose v2
- Java 21 (for local backend dev)
- Node 20 (for local frontend dev)

### 1. Start everything with Docker Compose

```bash
cd kafka-portfolio-project
docker compose up -d
```

| Service            | URL                                  |
|--------------------|--------------------------------------|
| Angular UI         | http://localhost:4200                |
| Order Service API  | http://localhost:8080                |
| Swagger UI         | http://localhost:8080/swagger-ui.html|
| Kafka UI           | http://localhost:9090                |
| Kibana             | http://localhost:5601                |
| Grafana            | http://localhost:3000 (admin/admin)  |
| Prometheus         | http://localhost:9191                |

### 2. Run the backend locally

```bash
cd backend/order-service
mvn spring-boot:run
```

### 3. Run the frontend locally

```bash
cd frontend
npm install
npm start          # http://localhost:4200
```

---

## REST API

| Method | Path                          | Description                        |
|--------|-------------------------------|------------------------------------|
| POST   | `/api/v1/orders`              | Create order → publishes to Kafka  |
| GET    | `/api/v1/orders`              | List all orders                    |
| GET    | `/api/v1/orders/{id}`         | Get single order                   |
| PATCH  | `/api/v1/orders/{id}/status`  | Update status → publishes to Kafka |
| DELETE | `/api/v1/orders/{id}`         | Delete order                       |

Full OpenAPI spec: `GET /api-docs`

---

## Testing

### Unit Tests
```bash
cd backend/order-service
mvn test
```

### Pact Consumer Contract Tests
```bash
mvn test -Dtest="*PactTest"
# Pact files generated in: target/pacts/
```

### Frontend Tests
```bash
cd frontend
npm test
```

---

## Monitoring

### Kibana (Log Analysis / ELK)
1. Open http://localhost:5601
2. Go to **Discover** → Create index pattern `order-service-*`
3. Filter by `logger_name`, `level`, or `message` fields

### Grafana (Metrics)
1. Open http://localhost:3000 (admin / admin)
2. Dashboard **"Order Service – Kafka Metrics"** is pre-provisioned
3. Panels: Orders published/consumed per second, publish failures, JVM heap, HTTP 5xx rate

### Prometheus
- Raw metrics: http://localhost:9191
- Spring Boot metrics exposed at: `GET /actuator/prometheus`

---

## CI/CD (GitHub Actions)

| Workflow | Trigger                | Jobs                                     |
|----------|------------------------|------------------------------------------|
| `ci.yml` | Push / PR to main      | Backend build + tests, Pact, Angular build, Docker push to GHCR |
| `cd.yml` | Successful CI on main  | SSH deploy to server via `docker compose pull && up` |

Required GitHub secrets:
- `PACT_BROKER_URL` / `PACT_BROKER_TOKEN` – optional, for Pact Broker publishing
- `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` – for CD deployment

---

## Technology Mapping (Arbeitsagentur Portfolio)

| Requirement                    | Implementation                                   |
|-------------------------------|--------------------------------------------------|
| Java                          | Java 21 (backend)                                |
| Spring Boot                   | Spring Boot 3.2, Spring Web, Spring Kafka        |
| REST                          | `OrderController` with OpenAPI / Swagger         |
| Kafka                         | `OrderProducer`, `OrderConsumer`, `KafkaConfig`  |
| Pact (contract testing)       | `OrderApiConsumerPactTest` + Pact Broker publish |
| Angular / TypeScript          | Angular 17 standalone components                 |
| GitHub Actions                | `ci.yml` (build+test+docker) + `cd.yml` (deploy) |
| Kibana                        | ELK stack via Logstash → Elasticsearch → Kibana  |
| Grafana                       | Pre-provisioned dashboard via Prometheus metrics |
| Fehlerbehebung / Infrastruktur| Actuator health, structured JSON logging, Docker |
