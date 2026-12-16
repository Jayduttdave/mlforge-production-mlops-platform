variable "aws_region" {
  description = "AWS region for all Phase 6 resources."
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Short project identifier used for resource naming and tags."
  type        = string
  default     = "mlforge"
}

variable "environment" {
  description = "Deployment environment name (e.g., dev, staging, prod)."
  type        = string
  default     = "prod"
}

variable "instance_type" {
  description = "EC2 instance type for running the MLForge API container (size per workload)."
  type        = string
  default     = "t3.small"
}

variable "root_volume_size" {
  description = "Root EBS volume size in GiB for the EC2 host."
  type        = number
  default     = 20

  validation {
    condition     = var.root_volume_size >= 16 && var.root_volume_size <= 100
    error_message = "root_volume_size must be between 16 and 100 GiB."
  }
}

variable "github_repository" {
  description = "GitHub repository in 'owner/repo' format allowed to assume the OIDC deploy role."
  type        = string

  validation {
    condition     = can(regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", var.github_repository))
    error_message = "github_repository must be in 'owner/repo' format."
  }
}

variable "github_branch" {
  description = "GitHub branch allowed to assume the OIDC deployment role."
  type        = string
  default     = "main"
}

variable "s3_bucket_name" {
  description = "Optional globally unique S3 bucket name; leave empty to auto-generate."
  type        = string
  default     = ""
}

variable "allowed_api_cidr" {
  description = "CIDR block allowed to reach the FastAPI port on EC2."
  type        = string
  default     = "0.0.0.0/0"
}

variable "api_port" {
  description = "TCP port exposed by the MLForge FastAPI container on EC2."
  type        = number
  default     = 8000
}

variable "create_oidc_provider" {
  description = "Whether to create the GitHub Actions OIDC IAM provider in this AWS account."
  type        = bool
  default     = true
}

variable "log_retention_days" {
  description = "CloudWatch Logs retention period in days."
  type        = number
  default     = 14
}

variable "model_name" {
  description = "Registered MLflow model name served by the EC2 API container."
  type        = string
  default     = "MLForge-Churn-Model"
}

variable "model_alias" {
  description = "Registered MLflow model alias served by the EC2 API container."
  type        = string
  default     = "approved"
}
