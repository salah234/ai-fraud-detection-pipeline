# Where Config happens (Kafka Topic, Spark (Processed Path), Raw Data Path)

KAFKA_TOPIC = 'ai_fraud_detection'
RAW_DATA = 'data/raw/PS_20174392719_1491204439457_log.csv'
PROCESSED_PATH = 'data/processed' # In /ingestion -> do a path join with this and the processed data
