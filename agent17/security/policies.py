from enum import Enum

class Permission(str, Enum):
    READ = "read"
    WRITE = "write"
    DELETE = "delete"

class Role(str, Enum):
    USER = "user"
    TRUSTED = "trusted"
    ADMIN = "admin"

ROLE_PERMISSIONS = {
    Role.USER: {
        Permission.READ,
    },
    Role.TRUSTED:{
        Permission.READ,
        Permission.WRITE
    },

    Role.ADMIN: {
        Permission.READ,
        Permission.WRITE,
        Permission.DELETE
    },
}

def has_permission(role: Role, permission: Permission) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, set())

