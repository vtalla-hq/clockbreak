variable "region" {
  type    = string
  default = "ca-west-1"
}

variable "instance_type" {
  type        = string
  description = "x86, because that is what the image was tested on"
  default     = "t3.small"
}

variable "monthly_budget_usd" {
  type    = number
  default = 20
  validation {
    condition     = var.monthly_budget_usd > 0
    error_message = "Set a budget above zero."
  }
}

variable "alert_email" {
  type        = string
  description = "Where budget alerts go. Keep it in terraform.tfvars, which git ignores."
  validation {
    condition     = can(regex("^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$", var.alert_email))
    error_message = "alert_email must be an email address."
  }
}

variable "repo_url" {
  type        = string
  description = "Public HTTPS address of this repository"
}

variable "git_ref" {
  type        = string
  description = "Full commit to run, so a rebuild gives the same server"
  validation {
    condition     = can(regex("^[0-9a-f]{40}$", var.git_ref))
    error_message = "git_ref must be a full 40-character commit."
  }
}
