output "url" {
  value = "http://${aws_instance.server.public_dns}"
}
