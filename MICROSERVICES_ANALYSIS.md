# Microservices Architecture Analysis & Refactoring Plan

## Current State Assessment

### ❌ **Critical Issues for Microservices**

1. **Monolithic Architecture**
   - All functionality (detection, recognition, enrollment) is in a single service
   - Tightly coupled components that should be independent services
   - No service boundaries or separation of concerns

2. **Missing Microservice Infrastructure**
   - ❌ No Docker containers
   - ❌ No Docker Compose for local orchestration
   - ❌ No service discovery mechanism
   - ❌ No API Gateway
   - ❌ No inter-service communication layer
   - ❌ No configuration management (environment variables, config services)
   - ❌ No health checks per service
   - ❌ No logging/monitoring infrastructure

3. **Code Structure Issues**
   - ✅ Fixed: Duplicate model definitions (now using models.py)
   - ❌ Shared singleton state (`CORE`) - not scalable across services
   - ❌ Hard-coded paths and configurations
   - ❌ Direct database access in business logic
   - ❌ No dependency injection

4. **Database & State Management**
   - ❌ Embedded SQLite database (not suitable for microservices)
   - ❌ In-memory state (`gallery_data`) - not shareable across instances
   - ❌ No database abstraction layer
   - ❌ No data consistency strategy

## Recommended Microservices Architecture

### **Service Breakdown**

```
┌─────────────────────────────────────────────────────────────┐
│                      API Gateway                            │
│                  (Routing & Orchestration)                  │
└─────────────┬──────────────┬──────────────┬────────────────┘
              │              │              │
    ┌─────────┘              │              └─────────┐
    │                        │                        │
┌───▼──────────┐    ┌────────▼───────┐    ┌─────────▼─────────┐
│  Detection   │    │  Recognition   │    │   Enrollment      │
│   Service    │    │    Service     │    │    Service        │
│              │    │                │    │                   │
│ - RetinaFace │    │ - ArcFace      │    │ - Gallery DB      │
│ - Face       │    │ - Embedding    │    │ - Identity Mgmt   │
│   Detection  │    │ - Matching     │    │ - Enrollment API  │
└──────────────┘    └────────┬───────┘    └─────────┬─────────┘
                             │                      │
                             └──────────┬───────────┘
                                        │
                              ┌─────────▼─────────┐
                              │  Database Service │
                              │  (PostgreSQL/     │
                              │   MongoDB)        │
                              └───────────────────┘
```

### **1. Detection Service**
**Responsibilities:**
- Face detection using RetinaFace
- Face alignment and cropping
- Returns bounding boxes and face crops

**API Endpoints:**
- `POST /detect` - Detect faces in image
- `POST /detect-and-align` - Detect and return aligned face crops

**Technology:**
- FastAPI
- RetinaFace
- OpenCV

---

### **2. Recognition Service**
**Responsibilities:**
- Face embedding extraction (ArcFace)
- Feature vector generation
- Face matching/search (can call Enrollment Service for gallery)

**API Endpoints:**
- `POST /extract-embedding` - Extract embedding from face image
- `POST /match` - Match embedding against gallery (calls Enrollment Service)

**Technology:**
- FastAPI
- DeepFace/ArcFace
- HTTP client for inter-service communication

---

### **3. Enrollment Service**
**Responsibilities:**
- Gallery database management
- Identity CRUD operations
- Embedding storage and retrieval
- Gallery indexing and search

**API Endpoints:**
- `POST /enroll` - Add new identity
- `GET /identities` - List all identities
- `GET /identities/{id}` - Get identity details
- `DELETE /identities/{id}` - Remove identity
- `POST /search` - Search gallery by embedding

**Technology:**
- FastAPI
- PostgreSQL/MongoDB (or keep SQLite for MVP)
- Database abstraction layer

---

### **4. API Gateway**
**Responsibilities:**
- Request routing to appropriate services
- Request aggregation
- Authentication/Authorization
- Rate limiting
- Load balancing

**Endpoints:**
- `POST /api/v1/detect` → Detection Service
- `POST /api/v1/recognize` → Orchestrates Detection + Recognition + Enrollment
- `POST /api/v1/enroll` → Enrollment Service
- `GET /api/v1/identities` → Enrollment Service

**Technology:**
- FastAPI (or Kong, Traefik, NGINX)

---

## Refactoring Steps

### **Phase 1: Fix Current Code Issues** ✅
- [x] Remove duplicate model definitions
- [ ] Add configuration management (environment variables)
- [ ] Add dependency injection
- [ ] Separate database logic

### **Phase 2: Extract Services**
- [ ] Create Detection Service
- [ ] Create Recognition Service  
- [ ] Create Enrollment Service
- [ ] Create API Gateway

### **Phase 3: Infrastructure**
- [ ] Add Dockerfiles for each service
- [ ] Create docker-compose.yml
- [ ] Add service discovery (Consul, etcd, or simple DNS)
- [ ] Add health check endpoints
- [ ] Add logging infrastructure

### **Phase 4: Inter-Service Communication**
- [ ] Implement HTTP client for service-to-service calls
- [ ] Add retry logic and circuit breakers
- [ ] Add request/response models for inter-service communication
- [ ] Add async message queue (optional: RabbitMQ, Redis)

### **Phase 5: Database Migration**
- [ ] Move from SQLite to PostgreSQL/MongoDB
- [ ] Add database migration scripts
- [ ] Implement connection pooling
- [ ] Add database abstraction layer

## Immediate Action Items

### 1. **Fix Code Structure** (Already Started)
```python
# ✅ Fixed: Use models.py instead of duplicate definitions
from .models import FaceDetectionOutput, RecognitionResult
```

### 2. **Add Configuration Management**
Create `config.py`:
```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    db_path: str = "data/face_recognition_gallery.db"
    model_name: str = "ArcFace"
    similarity_threshold: float = 0.50
    target_size: tuple = (112, 112)
    
    class Config:
        env_file = ".env"
```

### 3. **Remove Singleton Pattern**
Replace global `CORE` with dependency injection:
```python
# Instead of global CORE
def get_recognition_core():
    return RecognitionCore()

@api_router.post("/recognize")
async def recognize(core: RecognitionCore = Depends(get_recognition_core)):
    ...
```

### 4. **Create Service Structure**
```
services/
├── detection/
│   ├── app/
│   │   ├── main.py
│   │   ├── api.py
│   │   └── detection_service.py
│   ├── Dockerfile
│   └── requirements.txt
├── recognition/
│   ├── app/
│   │   ├── main.py
│   │   ├── api.py
│   │   └── recognition_service.py
│   ├── Dockerfile
│   └── requirements.txt
├── enrollment/
│   ├── app/
│   │   ├── main.py
│   │   ├── api.py
│   │   └── enrollment_service.py
│   ├── Dockerfile
│   └── requirements.txt
└── gateway/
    ├── app/
    │   ├── main.py
    │   └── routes.py
    ├── Dockerfile
    └── requirements.txt
```

## Testing Strategy

### Unit Tests
- Test each service independently
- Mock inter-service dependencies

### Integration Tests
- Test service-to-service communication
- Test API Gateway routing

### End-to-End Tests
- Test complete workflows (detect → recognize → enroll)

## Deployment Considerations

### Development
- Docker Compose for local development
- Hot reload for code changes

### Production
- Kubernetes for orchestration (or Docker Swarm)
- Service mesh (Istio, Linkerd) for advanced traffic management
- Monitoring (Prometheus, Grafana)
- Logging (ELK stack, Loki)

## Conclusion

**Current Status:** ❌ Not a microservices architecture
**Recommendation:** Start with Phase 1 and 2 to extract services, then add infrastructure in Phase 3.

The current codebase is well-structured for a monolithic application but needs significant refactoring to become a true microservices architecture.

