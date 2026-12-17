"""Load sample technology documents and their embeddings into PostgreSQL."""

import argparse
import logging
import os
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from rag_utils import (
    DEFAULT_EMBEDDING_MODEL as DEFAULT_MODEL,
    EMBEDDING_DIMENSION,
    connect_to_database,
    embed_texts,
    format_vector,
)


WORDS_PER_CHUNK = 120
CHUNK_OVERLAP = 20

# SAMPLE_DOCUMENTS = (
#     {
#         "source": "sample://software-engineering/api-design",
#         "title": "Designing reliable APIs",
#         "category": "software-engineering",
#         "text": (
#             "A reliable API uses consistent resource names, validates input at its "
#             "boundary, and returns predictable status codes. Clients should be able "
#             "to distinguish invalid requests from temporary service failures. "
#             "Documenting request formats, response shapes, and retry behavior helps "
#             "integrators build robust clients."
#         ),
#     },
#     {
#         "source": "sample://software-engineering/database-transactions",
#         "title": "Database transactions",
#         "category": "software-engineering",
#         "text": (
#             "A database transaction groups related changes into one logical unit. "
#             "Transactions help preserve consistency when several writes must either "
#             "all succeed or all be rolled back. Keep transactions focused, handle "
#             "errors explicitly, and use appropriate isolation levels when concurrent "
#             "requests can modify the same records."
#         ),
#     },
#     {
#         "source": "sample://technology/vector-search",
#         "title": "Vector search for retrieval",
#         "category": "retrieval",
#         "text": (
#             "An embedding represents text as a numeric vector so that semantically "
#             "related passages can be compared by distance. A retrieval system can "
#             "embed a user's query, find nearby document chunks, and provide those "
#             "chunks as grounded context to a language model. Chunk boundaries, "
#             "metadata filters, and the distance metric all affect retrieval quality."
#         ),
#     },
#     {
#         "source": "sample://technology/document-chunking",
#         "title": "Preparing documents for retrieval",
#         "category": "retrieval",
#         "text": (
#             "Documents are commonly split into smaller passages before indexing. "
#             "Chunks should retain enough surrounding context to be understandable "
#             "on their own, while remaining focused on a small number of related "
#             "ideas. Storing a stable document identifier, chunk position, source, "
#             "and descriptive metadata makes results easier to trace and update."
#         ),
#     },
# )

# # Set 1: Cloud & DevOps
# CLOUD_DEVOPS_DOCUMENTS = (
#     {
#         "source": "sample://cloud-devops/containerization",
#         "title": "Containerizing applications",
#         "category": "cloud-devops",
#         "text": (
#             "Containers package an application alongside its runtime dependencies "
#             "so it behaves consistently across development and production. "
#             "Keeping container images minimal reduces attack surface and speeds "
#             "up deployments. Use multi-stage builds to exclude build tools from "
#             "the final runtime image."
#         ),
#     },
#     {
#         "source": "sample://cloud-devops/infrastructure-as-code",
#         "title": "Infrastructure as code",
#         "category": "cloud-devops",
#         "text": (
#             "Defining cloud resources in version-controlled configuration files "
#             "makes environments reproducible and auditable. Teams can review "
#             "infrastructure changes through the same pull-request workflow used "
#             "for application code. Managing state files carefully prevents "
#             "configuration drift and accidental resource deletion."
#         ),
#     },
#     {
#         "source": "sample://cloud-devops/ci-cd-pipelines",
#         "title": "Continuous integration and delivery",
#         "category": "cloud-devops",
#         "text": (
#             "Automated pipelines run tests, linters, and security scans every "
#             "time code is pushed to a repository. Fast feedback loops help "
#             "developers catch regressions before changes reach shared branches. "
#             "Staged rollouts such as canary deployments limit the blast radius "
#             "when releasing new versions to production."
#         ),
#     },
#     {
#         "source": "sample://cloud-devops/observability",
#         "title": "Observability with logs, metrics, and traces",
#         "category": "cloud-devops",
#         "text": (
#             "Observability combines structured logs, time-series metrics, and "
#             "distributed traces to explain how a system behaves under load. "
#             "Metrics alert teams to anomalies, while traces pinpoint which "
#             "downstream service introduced latency. Correlating all three "
#             "signals with a shared request identifier speeds up incident triage."
#         ),
#     },
#     {
#         "source": "sample://cloud-devops/autoscaling",
#         "title": "Horizontal and vertical autoscaling",
#         "category": "cloud-devops",
#         "text": (
#             "Autoscaling adjusts compute capacity automatically in response to "
#             "traffic or resource utilization. Horizontal scaling adds or removes "
#             "stateless instances, whereas vertical scaling increases CPU or "
#             "memory on existing nodes. Setting cooldown periods and sensible "
#             "thresholds avoids rapid oscillation during brief traffic spikes."
#         ),
#     },
# )

# # Set 2: Cybersecurity
# CYBERSECURITY_DOCUMENTS = (
#     {
#         "source": "sample://cybersecurity/least-privilege",
#         "title": "Principle of least privilege",
#         "category": "cybersecurity",
#         "text": (
#             "Granting users and services only the permissions required for their "
#             "specific tasks limits potential damage if credentials are compromised. "
#             "Role-based access controls simplify permission management across "
#             "growing teams. Periodic access reviews help revoke stale privileges "
#             "when people change roles or leave an organization."
#         ),
#     },
#     {
#         "source": "sample://cybersecurity/tls-encryption",
#         "title": "Securing data in transit with TLS",
#         "category": "cybersecurity",
#         "text": (
#             "Transport Layer Security encrypts network traffic between clients "
#             "and servers to prevent eavesdropping and tampering. Certificates "
#             "issued by trusted authorities verify server identity during the "
#             "handshake. Automating certificate renewal avoids unexpected outages "
#             "caused by expired credentials."
#         ),
#     },
#     {
#         "source": "sample://cybersecurity/secrets-management",
#         "title": "Managing application secrets",
#         "category": "cybersecurity",
#         "text": (
#             "API keys, database passwords, and signing tokens should never be "
#             "hardcoded in source control. Dedicated secret managers encrypt "
#             "credentials at rest, audit every access, and support automated "
#             "rotation. Injecting secrets at runtime keeps sensitive values out "
#             "of build artifacts and container images."
#         ),
#     },
#     {
#         "source": "sample://cybersecurity/input-sanitization",
#         "title": "Preventing injection attacks",
#         "category": "cybersecurity",
#         "text": (
#             "Injection vulnerabilities occur when untrusted user input is "
#             "interpreted as code or database commands. Parameterized queries "
#             "separate SQL structure from data values, neutralizing most SQL "
#             "injection attempts. Output encoding and strict schema validation "
#             "provide additional layers of defense across web applications."
#         ),
#     },
#     {
#         "source": "sample://cybersecurity/mfa-authentication",
#         "title": "Multi-factor authentication",
#         "category": "cybersecurity",
#         "text": (
#             "Multi-factor authentication requires users to verify their identity "
#             "using at least two independent factors, such as a password and a "
#             "hardware security key. Phishing-resistant methods like passkeys "
#             "offer stronger protection than SMS-based one-time codes. Enforcing "
#             "MFA on administrative accounts drastically reduces account takeovers."
#         ),
#     },
# )

# # Set 3: Data Engineering
# DATA_ENGINEERING_DOCUMENTS = (
#     {
#         "source": "sample://data-engineering/etl-vs-elt",
#         "title": "Comparing ETL and ELT pipelines",
#         "category": "data-engineering",
#         "text": (
#             "Traditional ETL pipelines transform raw records before loading them "
#             "into a target warehouse, which works well when storage or compute "
#             "is constrained. ELT loads raw data first and relies on scalable "
#             "cloud warehouses to run transformations in place. Keeping raw "
#             "staging tables makes it easier to reprocess historical data when "
#             "business logic changes."
#         ),
#     },
#     {
#         "source": "sample://data-engineering/schema-evolution",
#         "title": "Handling schema evolution",
#         "category": "data-engineering",
#         "text": (
#             "Upstream data sources frequently add columns, rename fields, or "
#             "change data types over time. Backward-compatible schema contracts "
#             "prevent downstream dashboards and pipelines from breaking silently. "
#             "Using columnar formats like Parquet or Avro with a schema registry "
#             "enforces structure without sacrificing flexibility."
#         ),
#     },
#     {
#         "source": "sample://data-engineering/data-partitioning",
#         "title": "Partitioning large analytical tables",
#         "category": "data-engineering",
#         "text": (
#             "Partitioning divides a large dataset into smaller directories based "
#             "on a frequently filtered column such as event date or region. Query "
#             "engines can skip irrelevant partitions entirely, reducing both "
#             "latency and scan costs. Choosing a partition key with too many "
#             "distinct values creates excessive small files and hurts performance."
#         ),
#     },
#     {
#         "source": "sample://data-engineering/stream-processing",
#         "title": "Real-time stream processing",
#         "category": "data-engineering",
#         "text": (
#             "Stream processing frameworks evaluate events continuously as they "
#             "arrive rather than waiting for scheduled batch jobs. Windowing "
#             "operations group events by time intervals to compute rolling "
#             "aggregates like active users per minute. Watermarks help systems "
#             "handle late-arriving records without delaying results indefinitely."
#         ),
#     },
#     {
#         "source": "sample://data-engineering/data-quality-checks",
#         "title": "Automated data quality testing",
#         "category": "data-engineering",
#         "text": (
#             "Data quality checks validate freshness, completeness, uniqueness, "
#             "and referential integrity before datasets are published to consumers. "
#             "Catching null spikes or duplicate primary keys early prevents "
#             "flawed metrics from reaching executive reports. Treating data "
#             "assertions like unit tests builds trust across analytics teams."
#         ),
#     },
# )

# # Set 4: Machine Learning
# MACHINE_LEARNING_DOCUMENTS = (
#     {
#         "source": "sample://machine-learning/train-validation-test-split",
#         "title": "Splitting datasets for model evaluation",
#         "category": "machine-learning",
#         "text": (
#             "Dividing data into training, validation, and test sets prevents "
#             "overly optimistic performance estimates. The validation set guides "
#             "hyperparameter tuning, while the test set remains untouched until "
#             "final evaluation. For time-series data, splits should follow "
#             "chronological order to avoid leaking future information."
#         ),
#     },
#     {
#         "source": "sample://machine-learning/overfitting-regularization",
#         "title": "Preventing overfitting with regularization",
#         "category": "machine-learning",
#         "text": (
#             "Overfitting occurs when a model memorizes noise in the training "
#             "data and fails to generalize to unseen examples. Techniques such as "
#             "L2 weight decay, dropout, and early stopping constrain model "
#             "complexity. Gathering more diverse training examples often improves "
#             "generalization more effectively than tuning penalties alone."
#         ),
#     },
#     {
#         "source": "sample://machine-learning/precision-and-recall",
#         "title": "Balancing precision and recall",
#         "category": "machine-learning",
#         "text": (
#             "Accuracy can be misleading on imbalanced datasets where one class "
#             "dominates. Precision measures how many predicted positives are "
#             "actually correct, while recall measures how many real positives the "
#             "model successfully found. Adjusting the classification threshold "
#             "lets teams favor fewer false alarms or fewer missed detections."
#         ),
#     },
#     {
#         "source": "sample://machine-learning/feature-scaling",
#         "title": "Normalizing and standardizing features",
#         "category": "machine-learning",
#         "text": (
#             "Distance-based algorithms and gradient descent converge faster when "
#             "numeric features share a similar scale. Standardization centers "
#             "values around zero with unit variance, whereas min-max scaling maps "
#             "values into a fixed range. Scaling parameters must be fit only on "
#             "the training split and then applied consistently to validation data."
#         ),
#     },
#     {
#         "source": "sample://machine-learning/model-drift",
#         "title": "Monitoring model drift in production",
#         "category": "machine-learning",
#         "text": (
#             "Deployed models degrade over time as real-world user behavior and "
#             "input distributions shift away from training data. Tracking feature "
#             "distributions and prediction confidence surfaces data drift even "
#             "when ground-truth labels arrive late. Scheduled retraining pipelines "
#             "keep production models aligned with current patterns."
#         ),
#     },
# )

# # Set 5: Product Management
# PRODUCT_MANAGEMENT_DOCUMENTS = (
#     {
#         "source": "sample://product-management/user-interviews",
#         "title": "Conducting effective user interviews",
#         "category": "product-management",
#         "text": (
#             "Good user interviews focus on past behavior and concrete workflows "
#             "rather than hypothetical future preferences. Open-ended questions "
#             "uncover pain points and workarounds that quantitative analytics "
#             "cannot explain on their own. Synthesizing notes across several "
#             "interviews helps separate recurring problems from one-off requests."
#         ),
#     },
#     {
#         "source": "sample://product-management/prioritization-frameworks",
#         "title": "Prioritizing a product roadmap",
#         "category": "product-management",
#         "text": (
#             "Teams rarely have enough engineering capacity to build every good "
#             "idea at once. Frameworks that weigh expected user impact, strategic "
#             "alignment, confidence, and implementation effort make trade-offs "
#             "transparent. Revisiting priorities regularly ensures the roadmap "
#             "adapts to new customer feedback and market shifts."
#         ),
#     },
#     {
#         "source": "sample://product-management/ab-testing",
#         "title": "Running controlled A/B experiments",
#         "category": "product-management",
#         "text": (
#             "A/B tests randomly assign users to a control or treatment variant "
#             "to measure the causal impact of a product change. Defining a single "
#             "primary metric, guardrail metrics, and a minimum sample size before "
#             "launch prevents peeking bias. Experiments that show no lift still "
#             "provide value by saving teams from maintaining unnecessary complexity."
#         ),
#     },
#     {
#         "source": "sample://product-management/writing-prds",
#         "title": "Writing clear product requirements",
#         "category": "product-management",
#         "text": (
#             "A concise product requirements document aligns design, engineering, "
#             "and stakeholders around the problem being solved and what success "
#             "looks like. Explicitly listing non-goals and edge cases prevents "
#             "scope creep during implementation. Treating the document as a living "
#             "artifact keeps everyone informed as technical constraints emerge."
#         ),
#     },
#     {
#         "source": "sample://product-management/retention-metrics",
#         "title": "Measuring user retention and cohorts",
#         "category": "product-management",
#         "text": (
#             "Cohort retention tracks the percentage of users who return to a "
#             "product days or weeks after signing up. Flattening retention curves "
#             "indicate that a core group of users derives ongoing value from the "
#             "product. Comparing cohorts before and after onboarding improvements "
#             "shows whether changes genuinely improve long-term engagement."
#         ),
#     },
# )

# # Set 6: Personal Finance
# PERSONAL_FINANCE_DOCUMENTS = (
#     {
#         "source": "sample://personal-finance/emergency-fund",
#         "title": "Building an emergency fund",
#         "category": "personal-finance",
#         "text": (
#             "An emergency fund sets aside liquid cash to cover unexpected medical "
#             "bills, car repairs, or temporary job loss without relying on "
#             "high-interest debt. Most households target three to six months of "
#             "essential living expenses depending on income stability. Keeping "
#             "the reserve in a high-yield savings account balances accessibility "
#             "with modest interest growth."
#         ),
#     },
#     {
#         "source": "sample://personal-finance/compound-interest",
#         "title": "How compound interest grows wealth",
#         "category": "personal-finance",
#         "text": (
#             "Compound interest earns returns not only on the initial principal "
#             "but also on previously accumulated gains. Starting early often "
#             "matters more than contributing larger amounts later because time "
#             "amplifies exponential growth. Consistent, automated contributions "
#             "take advantage of compounding while reducing the urge to time the "
#             "market."
#         ),
#     },
#     {
#         "source": "sample://personal-finance/index-fund-diversification",
#         "title": "Diversifying with low-cost index funds",
#         "category": "personal-finance",
#         "text": (
#             "Broad-market index funds hold hundreds or thousands of companies "
#             "in a single fund, reducing the risk tied to any individual stock. "
#             "Low expense ratios let investors keep more of their long-term "
#             "returns compared to actively managed alternatives. Rebalancing "
#             "periodically maintains a target mix of equities and bonds aligned "
#             "with risk tolerance."
#         ),
#     },
#     {
#         "source": "sample://personal-finance/debt-repayment-strategies",
#         "title": "Avalanche vs. snowball debt repayment",
#         "category": "personal-finance",
#         "text": (
#             "The debt avalanche method directs extra payments toward the balance "
#             "with the highest interest rate, minimizing total interest paid over "
#             "time. The debt snowball method pays off the smallest balance first "
#             "to build psychological momentum through quick wins. Both approaches "
#             "require making minimum payments on all accounts to avoid late fees."
#         ),
#     },
#     {
#         "source": "sample://personal-finance/budgeting-basics",
#         "title": "Structuring a sustainable monthly budget",
#         "category": "personal-finance",
#         "text": (
#             "A practical budget assigns every unit of income to fixed needs, "
#             "discretionary wants, and future savings goals. Reviewing bank "
#             "statements from the past three months reveals recurring subscriptions "
#             "and spending leaks that are easy to overlook. Automating transfers "
#             "to savings right after payday ensures goals are funded before "
#             "discretionary spending begins."
#         ),
#     },
# )

# SAMPLE_DOCUMENTS = (
#     CLOUD_DEVOPS_DOCUMENTS
#     + CYBERSECURITY_DOCUMENTS
#     + DATA_ENGINEERING_DOCUMENTS
#     + MACHINE_LEARNING_DOCUMENTS
#     + PRODUCT_MANAGEMENT_DOCUMENTS
#     + PERSONAL_FINANCE_DOCUMENTS
# )



SAMPLE_DOCUMENTS = (
  
)

UPSERT_SQL = """
    INSERT INTO document_embeddings (
        uuid,
        document_id,
        chunk_id,
        text_chunk,
        visual_description,
        contextual_chunk,
        embedding_vector,
        document_type,
        content_type,
        document_source,
        document_category,
        file_name,
        page_number,
        sheet_name,
        excel_row_start,
        excel_row_end
    )
    VALUES (
        %s::uuid, %s::uuid, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s,
        %s, %s, %s, %s
    )
    ON CONFLICT (document_id, chunk_id) DO UPDATE SET
        text_chunk = EXCLUDED.text_chunk,
        contextual_chunk = EXCLUDED.contextual_chunk,
        embedding_vector = EXCLUDED.embedding_vector,
        document_type = EXCLUDED.document_type,
        content_type = EXCLUDED.content_type,
        document_source = EXCLUDED.document_source,
        document_category = EXCLUDED.document_category,
        file_name = EXCLUDED.file_name
"""


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []

    step = WORDS_PER_CHUNK - CHUNK_OVERLAP
    return [
        " ".join(words[start : start + WORDS_PER_CHUNK])
        for start in range(0, len(words), step)
    ]


def make_records() -> list[dict[str, object]]:
    """Build stable database records from the sample documents."""
    records = []
    for document in SAMPLE_DOCUMENTS:
        document_id = uuid5(NAMESPACE_URL, document["source"])
        for chunk_id, text_chunk in enumerate(chunk_text(document["text"])):
            records.append(
                {
                    "uuid": uuid5(NAMESPACE_URL, f"{document['source']}#{chunk_id}"),
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "text_chunk": text_chunk,
                    "contextual_chunk": f"{document['title']}\n\n{text_chunk}",
                    "document_type": "text",
                    "content_type": "text",
                    "document_source": document["source"],
                    "document_category": document["category"],
                    "file_name": document["title"],
                }
            )
    return records


def load_sample_data(
    database_url: str,
    model_name: str,
    api_key: str,
    site_url: str | None = None,
    site_name: str | None = None,
) -> int:
    records = make_records()
    embeddings = embed_texts(
        [record["contextual_chunk"] for record in records],
        model_name,
        api_key,
        site_url,
        site_name,
    )

    parameters = []
    for record, embedding in zip(records, embeddings):
        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError("The embedding model returned a vector with an invalid size.")
        parameters.append(
            (
                record["uuid"],
                record["document_id"],
                record["chunk_id"],
                record["text_chunk"],
                None,
                record["contextual_chunk"],
                format_vector(embedding),
                record["document_type"],
                record["content_type"],
                record["document_source"],
                record["document_category"],
                record["file_name"],
                None,
                None,
                None,
                None,
            )
        )

    connection = connect_to_database(database_url)
    try:
        cursor = connection.cursor()
        try:
            cursor.executemany(UPSERT_SQL, parameters)
            connection.commit()
        finally:
            cursor.close()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return len(parameters)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Embed sample technology documents and upsert them into PostgreSQL."
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL"),
        help="PostgreSQL connection URL (defaults to DATABASE_URL from the environment or .env).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL),
        help=f"OpenRouter embedding model (defaults to {DEFAULT_MODEL}).",
    )
    args = parser.parse_args()
    if not args.database_url:
        parser.error(
            "Provide --database-url, set DATABASE_URL, or add it to a local .env file."
        )
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("Set OPENROUTER_API_KEY in the environment or local .env file.")

    count = load_sample_data(
        args.database_url,
        args.model,
        api_key,
        os.getenv("OPENROUTER_SITE_URL"),
        os.getenv("OPENROUTER_SITE_NAME"),
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.info("Upserted %d document chunks into document_embeddings.", count)


if __name__ == "__main__":
    main()