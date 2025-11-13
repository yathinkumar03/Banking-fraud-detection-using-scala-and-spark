import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.{Pipeline, PipelineStage}
import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler, StandardScaler}
import org.apache.spark.ml.classification._
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator

object BankingFraudDetection {
  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("BankingFraudDetection")
      .master("local[*]")
      .config("spark.driver.memory", "4g")
      .config("spark.executor.memory", "4g")
      .config("spark.sql.shuffle.partitions", "4")
      .getOrCreate()

    import spark.implicits._
    spark.sparkContext.setLogLevel("ERROR")

    println("📂 Loading dataset...")
    var data = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("Bank_Transaction_Fraud_Detection.csv")

    println("✅ Dataset Loaded Successfully!")
    data.show(5, truncate = false)
    data.printSchema()

    // ============================================================
    // 1️⃣ CHECK & HANDLE MISSING VALUES
    // ============================================================
    println("\n🔹 Checking for missing values in each column...")
    val missingCounts = data.columns.map { colName =>
      val dataType = data.schema(colName).dataType.simpleString
      val condition = if (dataType.matches("double|float|integer|long")) {
        col(colName).isNull || isnan(col(colName))
      } else {
        col(colName).isNull || col(colName) === ""
      }
      data.filter(condition).count()
    }

    val totalMissing = missingCounts.sum
    val missingSummary = data.columns.zip(missingCounts)
      .map { case (colName, count) => f"$colName%-30s : $count" }
      .mkString("\n")

    println(missingSummary)
    println(s"Total Missing Values: $totalMissing")

    data = data.na.fill(0)

    // ============================================================
    // 2️⃣ REMOVE DUPLICATES
    // ============================================================
    val beforeCount = data.count()
    data = data.dropDuplicates()
    val afterCount = data.count()
    println(s"\n🔹 Removed Duplicates: ${beforeCount - afterCount}")

    // ============================================================
    // 3️⃣ REMOVE OUTLIERS
    // ============================================================
    if (data.columns.contains("Transaction_Amount")) {
      val quantiles = data.stat.approxQuantile("Transaction_Amount", Array(0.25, 0.75), 0.0)
      val Q1 = quantiles(0)
      val Q3 = quantiles(1)
      val IQR = Q3 - Q1
      val lowerBound = Q1 - 1.5 * IQR
      val upperBound = Q3 + 1.5 * IQR
      val beforeOutlierCount = data.count()
      data = data.filter(col("Transaction_Amount").between(lowerBound, upperBound))
      val afterOutlierCount = data.count()
      println(s"🔹 Removed Outliers: ${beforeOutlierCount - afterOutlierCount}")
    }

    // ============================================================
    // 4️⃣ FRAUD CLASS DISTRIBUTION
    // ============================================================
    println("\n📊 Fraud Class Distribution (Is_Fraud column):")
    val fraudCounts = data.groupBy("Is_Fraud").count().collect()
    fraudCounts.foreach { row =>
      val label = row.get(0).toString
      val count = row.getLong(1)
      val bar = "#" * Math.max((count / 500).toInt, 1)
      println(f"$label%-5s | $bar ($count)")
    }

    // ============================================================
    // 5️⃣ FILTER TO ENSURE BINARY FRAUD COLUMN
    // ============================================================
    println("\n⚙️ Filtering only rows where Is_Fraud ∈ {0, 1} for SVM compatibility...")
    data = data.filter($"Is_Fraud".isin(0, 1))
    println("Distinct Is_Fraud values after filtering:")
    data.select("Is_Fraud").distinct().show()

    // ============================================================
    // 6️⃣ CLEANING, ENCODING & SCALING
    // ============================================================
    val idCols = data.columns.filter(c =>
      c.toLowerCase.contains("id") || c.toLowerCase.contains("time") || c.toLowerCase.contains("date")
    )
    val cleanedData = data.drop(idCols: _*)

    val stringCols = cleanedData.dtypes.filter(_._2 == "StringType").map(_._1).filterNot(_ == "Is_Fraud")
    val numericCols = cleanedData.dtypes.collect {
      case (name, dtype) if Seq("DoubleType", "IntegerType", "FloatType", "LongType").contains(dtype) => name
    }

    val limitedStringCols = stringCols.filter { colName =>
      val distinctCount = cleanedData.select(colName).distinct().count()
      distinctCount <= 200
    }

    val indexers: Array[PipelineStage] = limitedStringCols.map { colName =>
      new StringIndexer()
        .setInputCol(colName)
        .setOutputCol(s"${colName}_indexed")
        .setHandleInvalid("keep")
    }

    val featureCols = numericCols ++ limitedStringCols.map(c => s"${c}_indexed")

    val assembler = new VectorAssembler()
      .setInputCols(featureCols)
      .setOutputCol("unscaledFeatures")

    val scaler = new StandardScaler()
      .setInputCol("unscaledFeatures")
      .setOutputCol("features")
      .setWithStd(true)
      .setWithMean(false)

    val labelIndexer = new StringIndexer()
      .setInputCol("Is_Fraud")
      .setOutputCol("label")
      .setHandleInvalid("skip")

    // ============================================================
    // ⚖️ BALANCE DATASET USING CLASS WEIGHTS
    // ============================================================
    val fraudCount = cleanedData.filter($"Is_Fraud" === 1).count().toDouble
    val legitCount = cleanedData.filter($"Is_Fraud" === 0).count().toDouble
    val total = fraudCount + legitCount

    val fraudWeight = total / (2.0 * fraudCount)
    val legitWeight = total / (2.0 * legitCount)

    println(s"\n⚖️ Class Weights: Fraud = $fraudWeight, Legit = $legitWeight")

    val weightedData = cleanedData.withColumn("classWeightCol",
      when($"Is_Fraud" === 1, fraudWeight)
        .otherwise(legitWeight)
    )

    val Array(train, test) = weightedData.randomSplit(Array(0.8, 0.2), seed = 1234)
    println(s"\n📊 Training samples: ${train.count()}, Testing samples: ${test.count()}")

    // ============================================================
    // 7️⃣ INITIAL MODEL TRAINING (for feature importance)
    // ============================================================
    val rfInitial = new RandomForestClassifier()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setNumTrees(50)
      .setMaxBins(1000)
      .setWeightCol("classWeightCol")

    val initialPipeline = new Pipeline().setStages(indexers ++ Array(labelIndexer, assembler, scaler, rfInitial))
    val initialModel = initialPipeline.fit(train)

    val rfModel = initialModel.stages.last.asInstanceOf[RandomForestClassificationModel]
    val importances = rfModel.featureImportances.toArray
    val featureImportancePairs = featureCols.zip(importances).sortBy(-_._2)

    println("\n🔥 Feature Importance Ranking (Top 20 Features):")
    featureImportancePairs.take(20).foreach { case (f, imp) => println(f"$f%-40s -> $imp%1.6f") }

    val topN = 25
    val topFeatures = featureImportancePairs.take(topN).map(_._1).filterNot(_ == "Is_Fraud")

    // ============================================================
    // 8️⃣ RETRAIN MODEL USING SELECTED FEATURES
    // ============================================================
    val assemblerSelected = new VectorAssembler()
      .setInputCols(topFeatures)
      .setOutputCol("unscaledFeatures")

    val scalerSelected = new StandardScaler()
      .setInputCol("unscaledFeatures")
      .setOutputCol("features")
      .setWithStd(true)
      .setWithMean(false)

    val rfFinal = new RandomForestClassifier()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setNumTrees(150)
      .setMaxDepth(10)
      .setWeightCol("classWeightCol")

    val finalPipeline = new Pipeline()
      .setStages(indexers ++ Array(labelIndexer, assemblerSelected, scalerSelected, rfFinal))

    val finalModel = finalPipeline.fit(train)
    println("\n🚀 Final Random Forest Trained with Class Weights")

    // ============================================================
    // 9️⃣ PREDICTIONS & METRICS
    // ============================================================
    val predictions = finalModel.transform(test)

    val metricsList = Seq(
      "accuracy" -> "Accuracy",
      "weightedPrecision" -> "Weighted Precision",
      "weightedRecall" -> "Weighted Recall",
      "f1" -> "F1 Score"
    )

    println("\n======================================")
    println("🏦 BANKING FRAUD DETECTION SUMMARY (Random Forest)")
    println("======================================")
    metricsList.foreach { case (metricName, pretty) =>
      val evaluator = new MulticlassClassificationEvaluator()
        .setLabelCol("label")
        .setPredictionCol("prediction")
        .setMetricName(metricName)
      val score = evaluator.evaluate(predictions)
      println(f"$pretty%-20s = $score%1.4f")
    }
    println("======================================")

    // ============================================================
    // 🔁 ADDITIONAL MODELS WITH CLASS WEIGHTS
    // ============================================================
    def trainAndEvaluate(model: PipelineStage, modelName: String): Unit = {
      val pipeline = new Pipeline()
        .setStages(indexers ++ Array(labelIndexer, assemblerSelected, scalerSelected, model))
      val trainedModel = pipeline.fit(train)
      val preds = trainedModel.transform(test)

      println(s"\n======================================")
      println(s"📈 RESULTS FOR $modelName")
      println("======================================")

      metricsList.foreach { case (metricName, pretty) =>
        val evaluator = new MulticlassClassificationEvaluator()
          .setLabelCol("label")
          .setPredictionCol("prediction")
          .setMetricName(metricName)
        val score = evaluator.evaluate(preds)
        println(f"$pretty%-20s = $score%1.4f")
      }
      println("======================================")
    }

    // Logistic Regression with class weights
    trainAndEvaluate(new LogisticRegression()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setMaxIter(100)
      .setWeightCol("classWeightCol"), "Logistic Regression (Weighted)")

    // Gradient Boosted Trees
    trainAndEvaluate(new GBTClassifier()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setMaxIter(100), "Gradient Boosted Trees")

    // ✅ Binary-only SVM
    trainAndEvaluate(new LinearSVC()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setMaxIter(100), "Support Vector Machine (SVM)")

   // ============================================================
// 💾 EXPORT PREPROCESSED DATA FOR DL MODELS
// ============================================================
val exportCols = topFeatures :+ "Is_Fraud"

println("\n💾 Preparing data for Deep Learning export...")

// ✅ Apply indexers first so *_indexed columns exist
val indexerPipeline = new Pipeline().setStages(indexers)
val indexedData = indexerPipeline.fit(weightedData).transform(weightedData)

// ✅ Now select only available top features and Is_Fraud
val availableCols = exportCols.filter(c => indexedData.columns.contains(c))
val exportedDF = indexedData.select(availableCols.map(col): _*)

println(s"Exporting ${availableCols.length} columns: " + availableCols.mkString(", "))

exportedDF.coalesce(1)
  .write.mode("overwrite")
  .option("header", "true")
  .option("delimiter", ",")
  .csv("cleaned_fraud_data")

println("✅ Exported preprocessed data to folder: cleaned_fraud_data/")


    spark.stop()
  }
}
