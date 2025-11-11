from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col, from_json, lit, rand, when, concat_ws
from pyspark.sql.types import StringType, StructType, StructField, DoubleType, IntegerType, ArrayType
import json
import os
import re
import sys
from datetime import datetime, timedelta
import random

# Initialize Spark
spark = SparkSession.builder \
    .appName("Fraud-Detection-LLM") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "2g") \
    .getOrCreate()


def generate_sample_banking_data(num_records=1000):
    """
    Generate realistic banking transaction data with some fraud patterns
    """

    # Sample data
    merchant_categories = [
        "Grocery Store", "Gas Station", "Restaurant", "Online Shopping",
        "Electronics Store", "Pharmacy", "Hotel", "Airline",
        "ATM Withdrawal", "Wire Transfer", "Jewelry Store", "Casino",
        "Department Store", "Coffee Shop", "Streaming Service"
    ]

    locations = [
        "New York, NY", "Los Angeles, CA", "Chicago, IL", "Houston, TX",
        "Miami, FL", "Seattle, WA", "Boston, MA", "Denver, CO",
        "London, UK", "Tokyo, Japan", "Moscow, Russia", "Lagos, Nigeria",
        "Mumbai, India", "Dubai, UAE", "Singapore"
    ]

    # Generate transactions
    transactions = []
    base_date = datetime.now() - timedelta(days=30)

    for i in range(num_records):
        # Normal transactions (80%)
        if random.random() < 0.8:
            amount = round(random.uniform(5, 500), 2)
            merchant = random.choice(merchant_categories[:10])  # Normal merchants
            location = random.choice(locations[:8])  # Domestic locations
            time_hour = random.randint(6, 23)  # Normal hours

        # Suspicious transactions (20%)
        else:
            # Pattern 1: Large unusual amounts
            if random.random() < 0.3:
                amount = round(random.uniform(2000, 9999), 2)
                merchant = random.choice(["Jewelry Store", "Wire Transfer", "Electronics Store"])
                location = random.choice(locations)
                time_hour = random.randint(0, 23)

            # Pattern 2: Unusual locations
            elif random.random() < 0.5:
                amount = round(random.uniform(100, 1000), 2)
                merchant = random.choice(merchant_categories)
                location = random.choice(locations[8:])  # International
                time_hour = random.randint(0, 5)  # Odd hours

            # Pattern 3: High-risk merchants
            elif random.random() < 0.7:
                amount = round(random.uniform(500, 3000), 2)
                merchant = random.choice(["Casino", "Wire Transfer", "Cryptocurrency Exchange"])
                location = random.choice(locations)
                time_hour = random.randint(0, 23)

            # Pattern 4: Multiple rapid transactions
            else:
                amount = round(random.uniform(50, 300), 2)
                merchant = random.choice(merchant_categories)
                location = random.choice(locations)
                time_hour = random.randint(0, 23)

        # Create transaction
        transaction_date = base_date + timedelta(
            days=random.randint(0, 30),
            hours=time_hour,
            minutes=random.randint(0, 59)
        )

        transactions.append({
            "transaction_id": f"TXN{i + 1:06d}",
            "customer_id": f"CUST{random.randint(1, 100):04d}",
            "amount": amount,
            "merchant": merchant,
            "location": location,
            "timestamp": transaction_date.strftime("%Y-%m-%d %H:%M:%S"),
            "card_last_4": f"{random.randint(1000, 9999)}",
            "transaction_type": random.choice(["purchase", "withdrawal", "transfer"])
        })

    # Create DataFrame
    df = spark.createDataFrame(transactions)
    df.show()

    # Add a description column that LLM will analyze
    df = df.withColumn(
        "transaction_description",
        concat_ws(
            " | ",
            concat_ws(": ", lit("Amount"), col("amount").cast("string")),
            concat_ws(": ", lit("Merchant"), col("merchant")),
            concat_ws(": ", lit("Location"), col("location")),
            concat_ws(": ", lit("Time"), col("timestamp")),
            concat_ws(": ", lit("Type"), col("transaction_type"))
        )
    )

    return df


def _process_partition(iter_rows):
    """Initialize LLM once per partition and analyze rows."""
    try:
        from langchain_classic.prompts import PromptTemplate
        from langchain_ollama import ChatOllama
    except Exception:
        for row in iter_rows:
            as_dict = row.asDict()
            as_dict["fraud_analysis_json"] = json.dumps({
                "fraud_risk": "error",
                "risk_score": 0,
                "reasoning": "LLM import failure",
                "red_flags": []
            })
            yield as_dict
        return

    ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1:latest")
    llm = ChatOllama(base_url=ollama_url, model=ollama_model, temperature=0)

    prompt_template = PromptTemplate(
        input_variables=["transaction"],
        template="""You are a fraud detection expert. Analyze this banking transaction for fraud indicators.

Transaction Details:
{transaction}

Consider these fraud indicators:
- Unusually high amounts (>$2000)
- Transactions in high-risk locations (international, unusual for customer)
- High-risk merchant categories (casinos, wire transfers, jewelry stores)
- Transactions at unusual hours (midnight to 5am)
- Multiple transactions in short time periods

Respond ONLY with a JSON object (no other text) with these exact keys:
- "fraud_risk": one of ["low", "medium", "high"]
- "risk_score": integer from 0-100
- "reasoning": brief explanation (max 100 chars)
- "red_flags": array of specific issues found

Example: {{"fraud_risk": "medium", "risk_score": 65, "reasoning": "Large amount at unusual hour", "red_flags": ["high_amount", "unusual_time"]}}"""
    )

    for row in iter_rows:
        desc = row["transaction_description"] if "transaction_description" in row else None
        if not desc:
            analysis_json = json.dumps({
                "fraud_risk": "unknown",
                "risk_score": 0,
                "reasoning": "No transaction data",
                "red_flags": []
            })
        else:
            try:
                prompt = prompt_template.format(transaction=desc)
                ai_message = llm.invoke(prompt)
                response = ai_message.content.strip()
                if "```json" in response:
                    response = response.split("```json")[1].split("```")[0].strip()
                elif "```" in response:
                    response = response.split("```")[1].split("```")[0].strip()

                parsed = None
                try:
                    parsed = json.loads(response)
                except json.JSONDecodeError:
                    match = re.search(r"\{.*\}", response, flags=re.S)
                    if match:
                        try:
                            parsed = json.loads(match.group(0))
                        except Exception:
                            parsed = None
                    if parsed is None:
                        start = response.find("{")
                        end = response.rfind("}")
                        if start != -1 and end != -1 and end > start:
                            try:
                                parsed = json.loads(response[start:end + 1])
                            except Exception:
                                parsed = None

                if parsed is None or not isinstance(parsed, dict):
                    norm = {
                        "fraud_risk": "unknown",
                        "risk_score": 0,
                        "reasoning": "Unable to parse LLM response",
                        "red_flags": [],
                    }
                else:
                    norm = dict(parsed)
                    risk_score = norm.get("risk_score", 0)
                    try:
                        risk_score = int(float(risk_score))
                    except Exception:
                        risk_score = 0
                    risk_score = max(0, min(100, risk_score))

                    flags = norm.get("red_flags", [])
                    if isinstance(flags, str):
                        try:
                            maybe_list = json.loads(flags)
                            flags = maybe_list if isinstance(maybe_list, list) else [flags]
                        except Exception:
                            flags = [flags]
                    elif flags is None:
                        flags = []
                    else:
                        flags = [str(x) for x in flags]

                    norm = {
                        "fraud_risk": norm.get("fraud_risk", "unknown"),
                        "risk_score": risk_score,
                        "reasoning": norm.get("reasoning", "Analysis incomplete"),
                        "red_flags": flags,
                    }

                analysis_json = json.dumps(norm)
            except Exception as e:
                analysis_json = json.dumps({
                    "fraud_risk": "error",
                    "risk_score": 0,
                    "reasoning": f"Error: {str(e)[:50]}",
                    "red_flags": []
                })

        as_dict = row.asDict()
        as_dict["fraud_analysis_json"] = analysis_json
        yield as_dict


def run_fraud_detection_pipeline(input_df, output_path, num_partitions=4):
    """
    Run fraud detection pipeline with LLM analysis
    """

    print(f"Total transactions to analyze: {input_df.count()}")
    print(f"Repartitioning to {num_partitions} partitions for parallel processing...")

    # Repartition for optimal processing
    # df_repartitioned = input_df.repartition(num_partitions)
    df_repartitioned = input_df.repartition(num_partitions)


    # Apply fraud detection LLM per-partition for efficiency
    print("Running LLM fraud detection analysis (per-partition)...")
    schema_with_json = StructType(input_df.schema.fields + [StructField("fraud_analysis_json", StringType(), True)])
    rdd_with_analysis = df_repartitioned.rdd.mapPartitions(_process_partition)
    df_with_analysis = spark.createDataFrame(rdd_with_analysis, schema_with_json)

    # Define schema for parsed fraud analysis
    analysis_schema = StructType([
        StructField("fraud_risk", StringType(), True),
        StructField("risk_score", IntegerType(), True),
        StructField("reasoning", StringType(), True),
        StructField("red_flags", ArrayType(StringType()), True)
    ])

    # Parse JSON response
    df_parsed = df_with_analysis.withColumn(
        "fraud_analysis",
        from_json(col("fraud_analysis_json"), analysis_schema)
    )

    # Extract fraud analysis fields
    df_final = df_parsed.select(
        col("transaction_id"),
        col("customer_id"),
        col("amount"),
        col("merchant"),
        col("location"),
        col("timestamp"),
        col("card_last_4"),
        col("transaction_type"),
        col("fraud_analysis.fraud_risk").alias("fraud_risk"),
        col("fraud_analysis.risk_score").alias("risk_score"),
        col("fraud_analysis.reasoning").alias("fraud_reasoning"),
        col("fraud_analysis.red_flags").alias("red_flags")
    )

    return df_final


def analyze_fraud_results(df_results):
    """
    Display fraud detection statistics
    """
    print("\n" + "=" * 80)
    print("FRAUD DETECTION ANALYSIS RESULTS")
    print("=" * 80)

    # Overall statistics
    total_txns = df_results.count()
    print(f"\nTotal Transactions Analyzed: {total_txns}")

    # Fraud risk distribution
    print("\n--- Fraud Risk Distribution ---")
    df_results.groupBy("fraud_risk") \
        .count() \
        .orderBy(col("count").desc()) \
        .show()

    # High risk transactions
    print("\n--- High Risk Transactions (Top 10) ---")
    df_results.filter(col("fraud_risk") == "high") \
        .orderBy(col("risk_score").desc()) \
        .select("transaction_id", "amount", "merchant", "location",
                "risk_score", "fraud_reasoning") \
        .show(10, truncate=50)

    # Average risk score by merchant
    print("\n--- Average Risk Score by Merchant ---")
    df_results.groupBy("merchant") \
        .agg({"risk_score": "avg", "transaction_id": "count"}) \
        .withColumnRenamed("avg(risk_score)", "avg_risk_score") \
        .withColumnRenamed("count(transaction_id)", "transaction_count") \
        .orderBy(col("avg_risk_score").desc()) \
        .show(10, truncate=40)

    # Transactions by amount range and risk
    print("\n--- Risk Distribution by Amount Range ---")
    df_results.withColumn(
        "amount_range",
        when(col("amount") < 100, "< $100")
        .when(col("amount") < 500, "$100 - $500")
        .when(col("amount") < 1000, "$500 - $1000")
        .when(col("amount") < 2000, "$1000 - $2000")
        .otherwise("> $2000")
    ).groupBy("amount_range", "fraud_risk") \
        .count() \
        .orderBy("amount_range", "fraud_risk") \
        .show()

    # Sample of flagged transactions
    print("\n--- Sample High-Risk Transaction Details ---")
    df_results.filter(col("fraud_risk").isin(["high", "medium"])) \
        .orderBy(col("risk_score").desc()) \
        .select("transaction_id", "customer_id", "amount", "merchant",
                "fraud_risk", "risk_score", "fraud_reasoning") \
        .show(5, truncate=60)


# Main execution
if __name__ == "__main__":
    print("=" * 80)
    print("BANKING FRAUD DETECTION WITH LANGCHAIN + LOCAL LLM")
    print("=" * 80)

    # Step 1: Generate sample data
    print("\n[Step 1] Generating sample banking transaction data...")
    sample_data = generate_sample_banking_data(num_records=100)

    print("\nSample transactions:")
    sample_data.select("transaction_id", "customer_id", "amount",
                       "merchant", "location", "timestamp").show(10, truncate=40)

    # Save sample data
    sample_data_path = "banking_transactions_input"
    sample_data.coalesce(1).write.mode("overwrite").parquet(sample_data_path)
    print(f"\nSaved sample data to: {sample_data_path}")

    # Step 2: Run fraud detection
    print("\n[Step 2] Running LLM-based fraud detection pipeline...")
    fraud_results = run_fraud_detection_pipeline(
        sample_data,
        output_path="fraud_analysis_results",
        num_partitions=4
    )

    # Step 3: Analyze results
    print("\n[Step 3] Analyzing fraud detection results...")
    analyze_fraud_results(fraud_results)

    # Step 4: Save results
    output_path = "fraud_analysis_results"
    print(f"\n[Step 4] Saving results to: {output_path}")
    fraud_results.coalesce(1).write.mode("overwrite").partitionBy("fraud_risk").parquet(output_path)

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {output_path}")
    print("Partitioned by fraud_risk for easy filtering")

    # Show final summary
    print("\n--- Final Summary ---")
    fraud_results.select("fraud_risk").groupBy("fraud_risk").count().show()

    spark.stop()
