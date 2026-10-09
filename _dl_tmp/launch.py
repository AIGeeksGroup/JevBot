import paramiko, sys

host = "connect.nmb2.seetacloud.com"; port = 39276
user = "root"; pwd = "CqarqlEpGRoj"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(host, port=port, username=user, password=pwd, timeout=30, banner_timeout=30, auth_timeout=30)

# upload script
sftp = c.open_sftp()
sftp.put(r"F:\JevBot\train\_dl_tmp\dl_fp4.sh", "/root/autodl-tmp/dl_fp4.sh")
sftp.close()

def run(cmd, timeout=120):
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', 'replace')
    err = stderr.read().decode('utf-8', 'replace')
    rc = stdout.channel.recv_exit_status()
    return rc, out, err

# chmod + launch in detached screen, output to log
rc, out, err = run("chmod +x /root/autodl-tmp/dl_fp4.sh && screen -dmS dlfp4 bash -c 'bash /root/autodl-tmp/dl_fp4.sh > /root/autodl-tmp/dl_fp4.log 2>&1'; echo launch_rc=$?")
print("LAUNCH:", out, err)

import time; time.sleep(6)
rc, out, err = run("screen -ls; echo '--- log ---'; cat /root/autodl-tmp/dl_fp4.log 2>&1; echo '--- du ---'; du -sh /root/autodl-tmp/models/matilda-jev-fp4 2>&1")
print(out)
if err.strip(): print("ERR:", err)

c.close()
