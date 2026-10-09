import sys, paramiko

def run(host, port, user, pwd, cmd, timeout=120):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, port=port, username=user, password=pwd, timeout=30,
              banner_timeout=30, auth_timeout=30)
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', 'replace')
    err = stderr.read().decode('utf-8', 'replace')
    rc = stdout.channel.recv_exit_status()
    c.close()
    return rc, out, err

if __name__ == '__main__':
    mode = sys.argv[1]
    host = sys.argv[2]; port = int(sys.argv[3]); user = sys.argv[4]; pwd = sys.argv[5]
    cmd = sys.argv[6]
    rc, out, err = run(host, port, user, pwd, cmd)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(f"===RC:{rc}===")
    print("===STDOUT===")
    print(out)
    if err.strip():
        print("===STDERR===")
        print(err)
