output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "model_bucket" {
  value = aws_s3_bucket.models.bucket
}

output "model_s3_uri" {
  value = "s3://${aws_s3_bucket.models.bucket}/${var.model_prefix}"
}

output "cluster_name" {
  value = aws_ecs_cluster.main.name
}

output "service_name" {
  value = aws_ecs_service.api.name
}

output "log_group" {
  value = aws_cloudwatch_log_group.api.name
}
