# Demo GIF for the README:  vhs demo/demo.tape   (run from the repo root; makes one real API call, ~$0.001)
# tern fixes two real bugs in demo/project, a fresh copy of which is made in /tmp/tern-demo.

Output demo/demo.gif

Set Shell "bash"
Set FontSize 15
Set Width 1150
Set Height 640
Set Padding 18
Set TypingSpeed 35ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PS1='$ ' && rm -rf /tmp/tern-demo && cp -R demo/project /tmp/tern-demo && cd /tmp/tern-demo"
Enter
Type "alias tern='uv run -q --project $OLDPWD tern'"
Enter
Type "clear"
Enter
Show

Type "python3 -m unittest -q 2>&1 | tail -1"
Sleep 400ms
Enter
Sleep 2s

Type 'tern -p "The tests fail. Find the bugs, fix them, and run the tests." --yes --max-cost 0.10'
Sleep 500ms
Enter
Wait+Screen@120s /\[done\]/
Sleep 3s

Type "python3 -m unittest -q 2>&1 | tail -1"
Sleep 400ms
Enter
Sleep 4s
