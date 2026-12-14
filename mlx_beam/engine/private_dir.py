"""A folder that only its owner can enter. Past the mode bits, an ACL can let
others in: macOS's extended ACL, and on Linux a default ACL, which each
folder and file made in the folder inherits."""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import struct
import sys
import tempfile
from pathlib import Path

# <sys/acl.h> on macOS.
ACL_TYPE_EXTENDED, ACL_EXTENDED_ALLOW, ACL_FIRST_ENTRY, ACL_NEXT_ENTRY = 0x100, 1, 0, -1
# <membership.h> on macOS.
ID_TYPE_UID = 0
# <linux/xattr.h>, <linux/posix_acl_xattr.h> and <linux/posix_acl.h>.
POSIX_ACL_ACCESS = "system.posix_acl_access"
POSIX_ACL_DEFAULT = "system.posix_acl_default"
POSIX_ACL_XATTR_VERSION = 2
ACL_USER_OBJ, ACL_USER, ACL_MASK = 0x01, 0x02, 0x10
# A file system without ACLs has none to read or remove.
NO_ACL_SUPPORT = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP})
# <sys/stdio.h> on macOS, <linux/fs.h> and <fcntl.h> on Linux.
RENAME_EXCL, RENAME_NOREPLACE, AT_FDCWD = 0x4, 0x1, -100


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_get_file.restype = ctypes.c_void_p
    libc.acl_get_file.argtypes = [ctypes.c_char_p, ctypes.c_int]
    libc.acl_get_entry.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    libc.acl_get_tag_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    libc.acl_get_qualifier.restype = ctypes.c_void_p
    libc.acl_get_qualifier.argtypes = [ctypes.c_void_p]
    libc.mbr_uuid_to_id.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    libc.acl_init.restype = ctypes.c_void_p
    libc.acl_init.argtypes = [ctypes.c_int]
    libc.acl_set_file.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    libc.acl_free.argtypes = [ctypes.c_void_p]
    return libc


def _acl_error(path: Path) -> OSError:
    code = ctypes.get_errno()
    return OSError(code, os.strerror(code), str(path))


def _names_user(libc: ctypes.CDLL, entry: ctypes.c_void_p, uid: int) -> bool:
    """The entry is for the user `uid`, not for a group or another user."""
    guid = libc.acl_get_qualifier(entry)
    if not guid:
        return False
    try:
        found, kind = ctypes.c_uint32(), ctypes.c_int()
        # A GUID that maps to no ID is someone else.
        if libc.mbr_uuid_to_id(guid, ctypes.byref(found), ctypes.byref(kind)) != 0:
            return False
        return kind.value == ID_TYPE_UID and found.value == uid
    finally:
        libc.acl_free(guid)


def _extended_acl_grants(path: Path, owner: int) -> int:
    libc = _libc()
    acl = libc.acl_get_file(os.fsencode(path), ACL_TYPE_EXTENDED)
    if not acl:
        # ENOENT: the folder has no extended ACL.
        if ctypes.get_errno() in {errno.ENOENT, *NO_ACL_SUPPORT}:
            return 0
        raise _acl_error(path)
    try:
        grants, entry, which = 0, ctypes.c_void_p(), ACL_FIRST_ENTRY
        while libc.acl_get_entry(acl, which, ctypes.byref(entry)) == 0:
            tag = ctypes.c_int()
            if libc.acl_get_tag_type(entry, ctypes.byref(tag)) != 0:
                raise _acl_error(path)
            if tag.value == ACL_EXTENDED_ALLOW and not _names_user(libc, entry, owner):
                grants += 1
            which = ACL_NEXT_ENTRY
        return grants
    finally:
        libc.acl_free(acl)


def posix_acl_grants(raw: bytes, owner: int) -> int:
    """Entries of a POSIX ACL in its xattr form that give a permission to
    someone other than `owner`; the mask and the owner's entries give none."""
    if len(raw) < 4 or (len(raw) - 4) % 8:
        raise ValueError(f"a POSIX ACL of {len(raw)} bytes is not whole")
    (version,) = struct.unpack_from("<I", raw)
    if version != POSIX_ACL_XATTR_VERSION:
        raise ValueError(f"a POSIX ACL of version {version} is not one this reads")
    grants = 0
    for offset in range(4, len(raw), 8):
        tag, perm, uid = struct.unpack_from("<HHI", raw, offset)
        if not perm or tag in (ACL_USER_OBJ, ACL_MASK):
            continue
        grants += not (tag == ACL_USER and uid == owner)
    return grants


def _default_acl_grants(path: Path, owner: int) -> int:
    try:
        raw = os.getxattr(path, POSIX_ACL_DEFAULT)
    except OSError as e:
        if e.errno in {errno.ENODATA, *NO_ACL_SUPPORT}:
            return 0
        raise
    return posix_acl_grants(raw, owner)


def acl_grants(path: Path) -> int:
    """ACL entries of the folder that give someone other than its owner
    access: allow entries of macOS's extended ACL; on Linux, entries of the
    default ACL, since the mode's group bits already mask the folder's own
    ACL."""
    owner = path.stat().st_uid
    if sys.platform == "darwin":
        return _extended_acl_grants(path, owner)
    if sys.platform.startswith("linux"):
        return _default_acl_grants(path, owner)
    return 0


def acl_removal(path: Path) -> str:
    """The command that removes the ACL `acl_grants` reads."""
    if sys.platform == "darwin":
        return f"chmod -N {path}"
    return f"setfacl -k {path}"


def drop_acl(path: Path) -> None:
    """Remove the ACL entries the folder inherited from its parent."""
    if sys.platform == "darwin":
        libc = _libc()
        empty = libc.acl_init(0)
        if not empty:
            raise _acl_error(path)
        try:
            if libc.acl_set_file(os.fsencode(path), ACL_TYPE_EXTENDED, empty) != 0:
                if ctypes.get_errno() not in NO_ACL_SUPPORT:
                    raise _acl_error(path)
        finally:
            libc.acl_free(empty)
        return
    if sys.platform.startswith("linux"):
        for name in (POSIX_ACL_DEFAULT, POSIX_ACL_ACCESS):
            try:
                os.removexattr(path, name)
            except OSError as e:
                if e.errno not in {errno.ENODATA, *NO_ACL_SUPPORT}:
                    raise


class NotPrivate(ValueError):
    """A folder made private had entries of another account."""


def rename_exclusive(source: Path, target: Path) -> None:
    """Rename `source` to `target`, or raise FileExistsError if `target`
    exists: `os.rename` puts a folder in the place of an empty one."""
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(target)
    if sys.platform == "darwin":
        failed = libc.renamex_np(old, new, RENAME_EXCL)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        failed = libc.renameat2(AT_FDCWD, old, AT_FDCWD, new, RENAME_NOREPLACE)
    else:
        raise OSError(errno.ENOSYS, "no rename that keeps a target", str(target))
    if failed:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(source), None, str(target))


def make_private_dir(path: Path) -> None:
    """Make `path` with mode 0700 and without the ACL entries it would
    inherit. The folder is made under a name of its own and takes `path`
    only when it is private and empty: a folder another account wrote into
    never becomes `path`, at this start or the next. FileExistsError: another
    process made `path` meanwhile; it stays as that process made it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        drop_acl(fresh)
    except OSError as e:
        raise OSError(
            e.errno,
            f"{fresh}, made in {path.parent}, keeps the ACL entries it inherits "
            f"({e.strerror}); make {path} with mode 0700 by hand{_removed(fresh)}",
        ) from e
    # Until its ACL was gone, others could open it or put entries into it.
    st = fresh.stat()
    if st.st_uid != os.getuid():
        raise NotPrivate(
            f"{fresh}, made for it, is owned by uid {st.st_uid}; the server runs "
            f"as uid {os.getuid()}: remove {fresh}"
        )
    if st.st_mode & 0o077:
        raise NotPrivate(
            f"{fresh}, made for it, was open to others right after it was made "
            f"(mode {stat.S_IMODE(st.st_mode):04o}): an ACL of {path.parent} "
            f"lets others change it; remove {fresh} and that ACL entry"
        )
    if any(fresh.iterdir()):
        raise NotPrivate(
            f"{fresh}, made for it, was not empty right after it was made: an "
            f"ACL of {path.parent} lets others add entries; remove {fresh} and "
            "that ACL entry"
        )
    try:
        rename_exclusive(fresh, path)
    except FileExistsError as e:
        raise FileExistsError(
            e.errno, f"{path} was made meanwhile{_removed(fresh)}", str(path)
        ) from e
    except OSError as e:
        raise OSError(
            e.errno,
            f"{fresh}, made in {path.parent}, cannot take the name {path.name} "
            f"({e.strerror}); make {path} with mode 0700 by hand{_removed(fresh)}",
        ) from e


def _removed(fresh: Path) -> str:
    """Remove the folder made for the name; the text names it if it stays."""
    try:
        fresh.rmdir()
    except OSError as kept:
        return f", and remove {fresh} ({kept.strerror})"
    return ""
