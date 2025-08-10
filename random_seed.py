import secrets

# مثال لتوليد سلسلة سداسية عشرية بطول 64 بايت (128 حرف هيكس)
secret = secrets.token_hex(64)
print(secret)
