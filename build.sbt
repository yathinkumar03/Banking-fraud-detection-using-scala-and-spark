name := "BankingFraudDetection"

version := "1.0"

scalaVersion := "2.12.18" // ✅ Spark is compatible with Scala 2.12

libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % "3.5.0",
  "org.apache.spark" %% "spark-sql" % "3.5.0",
  "org.apache.spark" %% "spark-mllib" % "3.5.0"
)
