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
ACL_USER_OBJ, ACL_USER, ACL_GROUP_OBJ, ACL_GROUP, ACL_MASK = 1, 2, 4, 8, 0x10
# A file system without ACLs has none to read or remove.
NO_ACL_SUPPORT = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP})
# A file system without a rename that keeps a target, such as FAT and exFAT
# on macOS.
NO_EXCLUSIVE_RENAME = frozenset({*NO_ACL_SUPPORT, errno.EINVAL, errno.ENOSYS})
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
    someone other than `owner`; the mask and the owner's entries give none,
    and the mask limits the named entries and the owning group."""
    if len(raw) < 4 or (len(raw) - 4) % 8:
        raise ValueError(f"a POSIX ACL of {len(raw)} bytes is not whole")
    (version,) = struct.unpack_from("<I", raw)
    if version != POSIX_ACL_XATTR_VERSION:
        raise ValueError(f"a POSIX ACL of version {version} is not one this reads")
    entries = [struct.unpack_from("<HHI", raw, o) for o in range(4, len(raw), 8)]
    # Without a mask entry the entries apply as they are.
    mask = next((perm for tag, perm, _ in entries if tag == ACL_MASK), 0o7)
    grants = 0
    for tag, perm, uid in entries:
        if tag in (ACL_USER, ACL_GROUP_OBJ, ACL_GROUP):
            perm &= mask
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


def _masks_the_owner_alone(path: Path, mode: int, owner: int) -> bool:
    """On Linux the group bits of a folder with an ACL are its mask, which
    lets no one in when the ACL gives a permission to the owner alone."""
    if not sys.platform.startswith("linux") or mode & 0o007:
        return False
    try:
        raw = os.getxattr(path, POSIX_ACL_ACCESS)
    except OSError as e:
        if e.errno in {errno.ENODATA, *NO_ACL_SUPPORT}:
            return False
        raise
    return posix_acl_grants(raw, owner) == 0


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


def drop_acl(path: Path) -> bool:
    """Remove the ACL entries the folder inherited from its parent. False
    on a file system without ACLs."""
    if sys.platform == "darwin":
        libc = _libc()
        empty = libc.acl_init(0)
        if not empty:
            raise _acl_error(path)
        try:
            if libc.acl_set_file(os.fsencode(path), ACL_TYPE_EXTENDED, empty) != 0:
                if ctypes.get_errno() not in NO_ACL_SUPPORT:
                    raise _acl_error(path)
                return False
        finally:
            libc.acl_free(empty)
        return True
    if sys.platform.startswith("linux"):
        for name in (POSIX_ACL_DEFAULT, POSIX_ACL_ACCESS):
            try:
                os.removexattr(path, name)
            except OSError as e:
                if e.errno in NO_ACL_SUPPORT:
                    return False
                if e.errno != errno.ENODATA:
                    raise
        return True
    return False


def why_open(path: Path) -> str | None:
    """Why others than the server's account can get into the folder, or
    None."""
    st = path.stat()
    if st.st_uid != os.getuid():
        return f"owned by uid {st.st_uid}, the server runs as uid {os.getuid()}"
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077 and not _masks_the_owner_alone(path, mode, st.st_uid):
        return f"mode {mode:04o} lets others in; make it 0700"
    grants = acl_grants(path)
    if grants:
        return (
            f"its ACL holds {grants} entries for others than its owner, which "
            f"can let them in; remove the ACL with {acl_removal(path)}"
        )
    return None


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
    never becomes `path`, at this start or the next. An account that can
    rename entries in the parent can still swap a folder in after the
    check, so the caller checks `path` again. On a file system
    without ACLs and without a rename that keeps a target (FAT, exFAT on
    macOS) the folder is made under its name. FileExistsError: another
    process made `path` meanwhile; it stays as that process made it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        carries_acls = drop_acl(fresh)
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
    if st.st_mode & 0o077 and not carries_acls:
        raise NotPrivate(
            f"{path.parent} is on a file system without ACLs that gives a new "
            f"folder mode {stat.S_IMODE(st.st_mode):04o}; mount it so that new "
            f"folders get mode 0700, or name a folder on another file system"
            f"{_removed(fresh)}"
        )
    if st.st_mode & 0o077:
        raise NotPrivate(
            f"{fresh}, made for it, was open to others right after it was made "
            f"(mode {stat.S_IMODE(st.st_mode):04o}): an ACL of {path.parent} "
            f"lets others change it; remove {fresh} and that ACL entry"
        )
    # A umask or an inherited ACL can leave the owner without access.
    os.chmod(fresh, 0o700)
    if any(fresh.iterdir()):
        raise NotPrivate(
            f"{fresh}, made for it, was not empty right after it was made: an "
            f"ACL of {path.parent} lets others add entries; remove {fresh} and "
            "that ACL entry"
        )
    try:
        rename_exclusive(fresh, path)
        return
    except FileExistsError as e:
        raise FileExistsError(
            e.errno, f"{path} was made meanwhile{_removed(fresh)}", str(path)
        ) from e
    except OSError as e:
        if carries_acls or e.errno not in NO_EXCLUSIVE_RENAME:
            raise OSError(
                e.errno,
                f"{fresh}, made in {path.parent}, cannot take the name {path.name} "
                f"({e.strerror}); make {path} with mode 0700 by hand"
                f"{_removed(fresh)}",
            ) from e
    fresh.rmdir()
    _make_in_place(path)


def _make_in_place(path: Path) -> None:
    """Make `path` under its own name: without ACLs only the mode lets
    others in, and the folder has mode 0700 from the start."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError as e:
        raise FileExistsError(e.errno, f"{path} was made meanwhile", str(path)) from e
    os.chmod(path, 0o700)
    reason = why_open(path)
    if reason:
        path.rmdir()
        raise NotPrivate(f"{path}, made for it: {reason}")


def _removed(fresh: Path) -> str:
    """Remove the folder made for the name; the text names it if it stays."""
    try:
        fresh.rmdir()
    except OSError as kept:
        return f", and remove {fresh} ({kept.strerror})"
    return ""
