# Project Deliverables (Weeks 1-10, Non-Development)

This document contains the design/specification and methodology deliverables for Weeks 1 to 10 (no coding/implementation). It is aligned with the dataset columns and ML approach used in your existing scripts (notably `case_info`, `judgement`, `proof_sentence`, `case_category`, `label`, and `case_type`).

## Week 1: Problem Identification, Requirement Analysis, and SRS

### Problem Statement
Courts face large case backlogs and manual processing of case files, hearing dates, and case status updates. This causes delays, loss of information, and difficulty in quickly finding similar historical cases. A decision-support system is needed to (1) manage case records and schedules digitally and (2) assist users with case-related insights using historical legal text.

### Objectives
1. Digital management of court cases and hearings.
2. Role-based access for judges/lawyers/clerk/admin.
3. Decision support via:
   - Retrieval of similar cases using legal-text similarity.
   - Classification of case labels (where labels exist in the dataset).

### Actors
Admin, Judge, Lawyer, Clerk, Guest (optional).

### Functional Requirements (sample wording for SRS)
1. Authentication: login/logout with role identification.
2. Case management: create, update, view, and search cases.
3. Hearing scheduling: add/update hearing dates per case and provide calendar views.
4. Notifications: notify users about hearing changes and upcoming hearings.
5. Prediction/Decision support:
   - Similar case search from a free-text query.
   - Label classification (when label exists in the training data).

### Non-Functional Requirements
1. Security: role-based access control, password hashing, token-based authorization.
2. Usability: simple UI for non-technical court staff.
3. Reliability: consistent case/hearing data with audit logging.
4. Performance: fast case search and responsive dashboards.

### SRS Deliverable (structure to include in your report)
1. Introduction, Purpose, Scope
2. Overall Description (product perspective, user roles, constraints)
3. Specific Requirements
   - Functional requirements (numbered F1..)
   - Non-functional requirements (NFR..)
4. External Interface Requirements (web UI, REST API, DB)
5. Other Requirements (audit logs, backup/restore, future enhancement assumptions)

## Week 2: System Design and Architecture (UML + DFD)

### Architecture (3-tier)
1. Client layer: Web UI for Admin/Judge/Lawyer/Clerk.
2. Application layer: REST API service for authentication, cases, hearings, notifications, and decision support.
3. Data/ML layer:
   - Relational database for application data.
   - ML components for (a) TF-IDF similarity retrieval and (b) TF-IDF + LogisticRegression label classification.

### Use Case Diagram (text version)
Actors: Admin, Judge, Lawyer, Clerk.
Use cases (examples):
- Login/Logout
- Manage Users (Admin)
- Create/Update/View/Search Case (Clerk/Lawyer; read permissions depend on role)
- Schedule Hearing (Clerk/Judge; restricted based on role)
- View Case Details (all authorized roles)
- Search Similar Cases (Judge/Lawyer)
- Get Predicted Label (Judge/Lawyer where enabled)
- View Dashboard/Reports (Admin)
- Manage Notifications (all authorized roles)

### ER Diagram (high-level entities)
`User`, `Case`, `Hearing`, `Document`, `Notification`, `DecisionSupportQuery`, `DecisionSupportResult`, `AuditLog`.

### Sequence Diagrams (key flows)
1. Register/Authenticate user
   - UI -> Auth API -> DB -> UI
2. Similar case search (decision support)
   - UI -> Decision Support API -> ML retrieval -> store result -> UI

### DFD (Level 0 / Level 1) - description
External entities: Judge, Lawyer, Clerk, Admin.
Processes: Authentication, Case Management, Scheduling, Notification, Decision Support.
Data stores: Users DB, Cases DB, Hearings DB, Notifications DB, Decision support history/logs.

## Week 3: Database Design (Schema) and Backend Connection (Design/Spec)

### Core tables (design/spec)
`users`
- user_id (PK), name, email, password_hash, role, created_at

`cases`
- case_id (PK)
- case_number (unique)
- case_type, case_category (from dataset-style fields)
- court_name
- filing_date, status
- parties (petitioner/respondent as text or normalized tables)
- assigned_judge_id (FK -> users)
- case_info_text (legal narrative used for ML retrieval/classification)
- judgement_text (legal judgement summary/text used for ML retrieval/classification)
- proof_sentence_text (if available in your source; used for cleaning logic)

`hearings`
- hearing_id (PK)
- case_id (FK)
- hearing_date, courtroom, remarks, next_hearing_date

`documents`
- document_id (PK)
- case_id (FK)
- file_name, file_path_or_blob_ref, uploaded_by, uploaded_at

`notifications`
- notification_id (PK)
- user_id (FK)
- notification_type, message, is_read, created_at

`decision_support_queries`
- query_id (PK)
- case_id (optional FK if query is case-linked)
- query_text (free-text query)
- created_by_user_id, created_at

`decision_support_results`
- result_id (PK)
- query_id (FK)
- retrieval_top_k (int)
- retrieved_case_ids (can be stored as a join table in normalized schema)
- similarity_scores (store aligned scores or store in join table)
- predicted_label (optional, if classifier is enabled)
- classifier_confidence (optional)
- model_version, created_at

`audit_logs`
- audit_id (PK)
- actor_user_id, action_type, entity_type, entity_id, old_value, new_value, created_at

### Backend connection (design/spec)
- The application layer uses ORM/repositories to CRUD each table.
- Decision support endpoints call ML services/components and then write `decision_support_results`.
- All write operations create an audit log record.

## Week 4: UI/UX Design (Login, Dashboard, Case, Prediction)

### Login Page
- Fields: email, password
- Validation: incorrect credentials message
- Redirect after login based on role

### Dashboard (role-aware)
- Admin:
  - Total cases, pending/disposed counts
  - Charts by case_category / case_type
  - System alerts/notification stats
- Judge/Lawyer:
  - Upcoming hearings list
  - Recent cases assigned/handled
  - Quick access search box
- Clerk:
  - Add new case form access
  - Today hearings
  - Task list (e.g., pending scheduling)

### Case List Page
- Filters: case_number, case_type, case_category, status, court, assigned judge
- Table view: case_number, parties, status, next hearing
- Actions: `View`, `Edit` (role-based)

### Case Detail Page
Tabs:
1. Summary (case header)
2. Hearings (timeline and upcoming)
3. Documents (list)
4. Decision Support (Prediction/Similar Cases)

### Decision Support / Prediction Page (aligned to your ML code)
Two sections:
1. Similar Cases Search
   - Input: free-text query
   - Output: top-K similar cases with similarity scores
2. Label Prediction (optional)
   - Input: uses stored case text or user-provided text
   - Output: predicted `label` with confidence (where classifier is enabled)

## Week 5: REST API Specification (Design/Contract)

### Base URL
`/api/v1`

### Authentication
- `POST /auth/login`
  - Request: `{ email, password }`
  - Response: `{ accessToken, role, userId }`

### Users (Admin only)
- `GET /users`
- `POST /users`

### Cases
- `GET /cases?filters...`
- `POST /cases`
- `GET /cases/{caseId}`
- `PUT /cases/{caseId}`
- `POST /cases/{caseId}/documents` (optional)

### Hearings
- `GET /cases/{caseId}/hearings`
- `POST /cases/{caseId}/hearings`
- `PUT /hearings/{hearingId}`

### Decision Support
- `POST /decision-support/similar`
  - Request: `{ queryText, caseId? , topK? }`
  - Response: `{ results: [{ caseId, similarityScore, caseCategory, caseType, name? }] }`
- `POST /decision-support/predict-label`
  - Request: `{ caseId? , text? }`
  - Response: `{ predictedLabel, confidence, modelVersion }`

### Notifications
- `GET /notifications`
- `PATCH /notifications/{id}` (mark read)

## Week 6: Authentication and Role-Based Access Control (Design)

### Authentication approach
- Token-based auth (conceptually JWT/Bearer token).
- Token payload includes `userId` and `role`.
- Every protected API checks role and permissions.

### RBAC Matrix (example)
| Feature | Admin | Judge | Lawyer | Clerk |
|---|---|---|---|---|
| Login | Yes | Yes | Yes | Yes |
| Manage Users | Yes | No | No | No |
| Create Case | No | No | Yes | Yes |
| Update Case | Yes | Yes | Yes (own scope) | Yes |
| Schedule Hearing | No (or limited) | Yes | No | Yes |
| Search Similar Cases | Yes | Yes | Yes | No |
| Predict/Classifier label | Yes (if enabled) | Yes | Yes | No |
| View Dashboards | Yes | Yes | Yes | Yes |

### Security notes for report
- Passwords stored as salted hashes.
- Audit logs for case/hearing updates.
- Input validation to prevent malformed payloads.

## Week 7: Case Management Module (File/Update/View/Search) - Design

### Case lifecycle (example states)
Registered -> Pending Hearing -> Under Trial -> Judgment Reserved -> Disposed/Closed

### Update rules (design)
- Allowed editable fields depend on role.
- Any update writes to `audit_logs`.

### Search rules (design)
- Filter by `case_number`, `case_type`, `case_category`, `status`, and court.
- Text search for parties and case_info_text (where applicable).

## Week 8: Hearing Scheduling, Calendar View, Notifications - Design

### Scheduling constraints
- Prevent overlapping hearing slots for the same courtroom/judge (conceptually).
- Store `next_hearing_date` and `remarks`.

### Calendar view
- Month and week view for:
  - Judge (hearings assigned)
  - Courtroom (slots and availability)
- Color coding by case status / priority (if you add priority later).

### Notification triggers
- Hearing created/updated -> notify relevant roles.
- Upcoming hearing reminder -> notify at a configured interval (e.g., 2 days before).
- Case status changes -> notify assigned judge/lawyer.

## Week 9: ML Data Collection, Preprocessing, and Feature Selection (Methodology)

This section matches your existing ML pipeline logic.

### Dataset inputs (dataset-style fields)
Expected columns used by your scripts:
- `case_info` (legal case narrative)
- `judgement` (judgement text)
- `proof_sentence` (used for cleaning length threshold)
- `name`
- `case_category`
- `case_type` (used in output display)
- `label` (used for classification)

### Cleaning rules (methodology description)
Your cleaning logic follows these rules:
1. Create length features:
   - `len_info` from `case_info`
   - `len_judg` from `judgement`
   - `len_proof` from `proof_sentence`
2. Remove rows with:
   - Minimal text in both `case_info` and `judgement` (length thresholds)
   - Completely empty text
   - Very short `proof_sentence`
   - Missing or empty `label`
   - Duplicate `name` or duplicate pair text (when both `case_info` and `judgement` duplicates)

### Text representation (feature construction)
- Combine text as: `case_info + " " + judgement`
- Build TF-IDF features over the combined text with:
  - `ngram_range=(1,2)`
  - `stop_words="english"`
  - `max_features` capped (your code default: 50000)

### Feature selection (what you should describe in the report)
1. Vocabulary capping (`max_features`) to reduce noise and computation.
2. N-gram setting (`(1,2)`) to capture both single terms and short phrases.
3. Use cleaning to reduce label noise (filtering short/duplicate/empty samples).
4. Optional: evaluate different `max_features` and n-gram ranges (document what you tried).

### Two ML tasks used in your code
1. Retrieval / Similarity Search
   - Query is converted to TF-IDF vector
   - Similarity computed using cosine similarity (via linear kernel on TF-IDF)
   - Output ranked top-K similar cases with similarity scores
2. Label Classification
   - Train Logistic Regression on TF-IDF vectors to predict `label`
   - Can be used for:
     - predicting `label` for new text, and/or
     - detecting potentially noisy labels by high-confidence disagreement

## Week 10: Model Training, Testing, and Performance Evaluation (Methodology + Templates)

### Training plan (methodology)
For each task:
1. Retrieval task (similarity)
   - Build TF-IDF vectorizer on cleaned dataset
   - Create document matrix once
   - For each query, compute similarity and rank top-K
2. Classification task
   - Fit TF-IDF vectorizer on cleaned dataset texts
   - Fit Logistic Regression on TF-IDF features and `label`

### Testing strategy (what to evaluate)
Because your code provides direct similarity and classification, you can evaluate:
1. Retrieval quality
   - If ground-truth labels exist: measure Precision@K / Recall@K by checking whether retrieved top-K matches expected `label` or `case_category`.
2. Classification quality
   - Train/test split (e.g., 80/20) and compute:
     - Accuracy
     - Macro-F1 (important if classes are imbalanced)
     - Confusion matrix

### Noise detection evaluation (optional, if you include it)
If you use high-confidence disagreement:
- Report count of flagged noisy-label rows for a given `prob_threshold` (e.g., 0.9).
- Describe how changing the threshold affects:
  - number of flagged samples
  - expected precision of detected noise (qualitative description if exact ground truth is unavailable)

### Results templates (paste into report)
#### Retrieval (Similarity Search)
| Metric | Value |
|---|---|
| Precision@K (K=5) | TODO |
| Precision@K (K=10) | TODO |
| Recall@K (K=10) | TODO |

#### Classification (Label Prediction)
| Metric | Value |
|---|---|
| Accuracy | TODO |
| Macro-F1 | TODO |
| Best probability threshold (if applicable) | TODO |

### Model selection criteria (what to write)
Select the model/configuration that provides:
- Highest retrieval Precision@K for decision support quality
- Highest Macro-F1 for label prediction robustness
- Reasonable computation time (bounded by TF-IDF max_features)

---
If you want, tell me your college/university report format (word/PDF headings). I can convert this into a formatted Week 1-10 report with the exact headings you need.

