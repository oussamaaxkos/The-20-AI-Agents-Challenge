from security.policies import (
    Role,
    Permission,
    has_permission,
)

role = Role.TRUSTED

tests = [
    Permission.READ,
    Permission.WRITE,
    Permission.DELETE,
]

for permission in tests:
    result = has_permission(role, permission)

    print(
        f"{permission.value}: "
        f"{'ALLOWED' if result else 'DENIED'}"
    )
