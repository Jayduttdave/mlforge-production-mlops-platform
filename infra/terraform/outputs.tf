output "ecr_repository_url" {
  description = "Amazon ECR repository URL for mlforge-api."
  value       = aws_ecr_repository.api.repository_url
}

output "s3_bucket_name" {
  description = "Durable S3 bucket for MLForge datasets and MLflow artifacts."
  value       = aws_s3_bucket.artifacts.bucket
}

output "ec2_instance_id" {
  description = "EC2 instance ID running MLForge API."
  value       = aws_instance.api.id
}

output "ec2_public_ip" {
  description = "Public IP address of the MLForge EC2 instance."
  value       = aws_instance.api.public_ip
}

output "ec2_api_url" {
  description = "Base HTTP URL for the deployed MLForge FastAPI endpoint."
  value       = "http://${aws_instance.api.public_ip}:${var.api_port}"
}

output "security_group_id" {
  description = "Security group ID attached to the MLForge EC2 instance."
  value       = aws_security_group.api.id
}

output "deployment_role_arn" {
  description = "IAM Role ARN assumed by GitHub Actions via OIDC."
  value       = aws_iam_role.github_deploy.arn
}

output "ec2_instance_role_arn" {
  description = "IAM Role ARN attached to the EC2 instance profile."
  value       = aws_iam_role.ec2.arn
}

output "cloudwatch_log_group_api" {
  description = "CloudWatch Log Group receiving MLForge API container logs."
  value       = aws_cloudwatch_log_group.api.name
}

output "cloudwatch_log_group_mlflow" {
  description = "CloudWatch Log Group receiving internal MLflow server logs."
  value       = aws_cloudwatch_log_group.mlflow.name
}
