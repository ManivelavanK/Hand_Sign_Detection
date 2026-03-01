# 🔑 ngrok Setup Guide (2 Minutes)

## Step 1: Sign Up (Free)

1. Go to: **https://dashboard.ngrok.com/signup**
2. Sign up with Google/GitHub (fastest) or email
3. It's completely FREE!

---

## Step 2: Get Your Authtoken

1. After signing up, you'll see your authtoken
2. Or go to: **https://dashboard.ngrok.com/get-started/your-authtoken**
3. Copy the token (looks like: `2abc123def456ghi789jkl`)

---

## Step 3: Install Authtoken

Open Command Prompt where ngrok.exe is located and run:

```bash
ngrok authtoken YOUR_TOKEN_HERE
```

Example:
```bash
ngrok authtoken 2abc123def456ghi789jkl
```

You'll see:
```
Authtoken saved to configuration file: C:\Users\...\.ngrok2\ngrok.yml
```

---

## Step 4: Start ngrok

Now run:
```bash
ngrok http 5000
```

✅ It will work now!

---

## 🎯 Complete Commands

```bash
# 1. Navigate to ngrok folder
cd C:\path\to\ngrok

# 2. Install authtoken (one-time only)
ngrok authtoken YOUR_TOKEN_HERE

# 3. Start ngrok
ngrok http 5000

# 4. Copy your public link
# Example: https://abc123.ngrok-free.app
```

---

## 📝 Quick Summary

1. **Sign up:** https://dashboard.ngrok.com/signup (30 seconds)
2. **Copy token:** https://dashboard.ngrok.com/get-started/your-authtoken
3. **Install token:** `ngrok authtoken YOUR_TOKEN`
4. **Start ngrok:** `ngrok http 5000`
5. **Get link:** Copy the https://xxx.ngrok-free.app URL

---

## ✅ After Setup

You only need to do this ONCE. After that, just run:
```bash
ngrok http 5000
```

And you'll get your public link instantly!

---

## 🆓 Free Plan Includes:

- ✅ Public HTTPS URLs
- ✅ Unlimited tunnels
- ✅ 1 online ngrok process
- ✅ 40 connections/minute
- ✅ Perfect for demos!

---

## 🚀 Alternative: Use Local Network (No Signup)

If you don't want to sign up, use local network instead:

1. Find your IP:
   ```bash
   ipconfig
   # Look for IPv4: 192.168.1.XXX
   ```

2. Share this URL:
   ```
   http://192.168.1.XXX:5000
   ```

**Note:** Only works on same WiFi network.

---

## 💡 Recommended: Just Sign Up

ngrok signup takes 30 seconds and gives you:
- ✅ Public link accessible anywhere
- ✅ HTTPS security
- ✅ Works outside your network
- ✅ Professional for demos

**Total time: 2 minutes including signup!**
