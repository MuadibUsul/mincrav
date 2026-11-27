/**
 * MC-AutoStudio V2.0 — Route B Mineflayer Director Bot
 *
 * Usage:
 *   ./runtime/node/node.exe backend/pipeline/bot_scripts/director_bot.js <shot_json_path>
 *
 * Stdout protocol markers consumed by `mc_bot_renderer.py`:
 *   BOT_READY
 *   RECORD_START
 *   ACTION_DONE: <index>/<total>
 *   RECORD_STOP
 */

"use strict";

const fs = require("fs");
const path = require("path");

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runDirector() {
  const shotJsonPath = process.argv[2];
  if (!shotJsonPath) {
    console.error("Usage: node director_bot.js <shot_json_path>");
    process.exit(2);
  }

  const payload = JSON.parse(fs.readFileSync(path.resolve(shotJsonPath), "utf8"));
  const host = payload.server_host || "127.0.0.1";
  const port = Number(payload.server_port || 25565);
  const durationMs = Math.max(500, Math.round(Number(payload.duration_sec || 3.0) * 1000));
  const actions = Array.isArray(payload.bot_actions) ? payload.bot_actions : [];
  const botNames = Array.from(
    new Set(
      actions
        .map((a) => (a && a.bot ? String(a.bot) : "Steve"))
        .concat(Array.isArray(payload.actor_names) ? payload.actor_names : [])
    )
  );
  if (botNames.length === 0) {
    botNames.push("Steve");
  }

  const mineflayer = require("mineflayer");
  const { pathfinder, Movements, goals } = require("mineflayer-pathfinder");
  const Vec3 = require("vec3");

  const bots = new Map();

  async function spawnBot(username) {
    return new Promise((resolve, reject) => {
      const bot = mineflayer.createBot({
        host,
        port,
        username,
        auth: "offline",
      });
      bot.loadPlugin(pathfinder);

      const timer = setTimeout(() => {
        try {
          bot.quit();
        } catch (_) {}
        reject(new Error(`Timed out waiting for bot ${username} to spawn on ${host}:${port}`));
      }, 20000);

      bot.once("spawn", () => {
        clearTimeout(timer);
        const movements = new Movements(bot);
        bot.pathfinder.setMovements(movements);
        bots.set(username, bot);
        resolve(bot);
      });

      bot.once("error", (err) => {
        clearTimeout(timer);
        reject(err);
      });
    });
  }

  try {
    for (const name of botNames) {
      await spawnBot(name);
    }
    console.log("BOT_READY");
    console.log("RECORD_START");

    const startTime = Date.now();

    for (let i = 0; i < actions.length; i++) {
      const act = actions[i] || {};
      const botName = act.bot || botNames[0];
      const bot = bots.get(botName) || bots.values().next().value;
      const cmd = String(act.cmd || "wait").toLowerCase();

      if (cmd === "walk_to" && Array.isArray(act.pos) && act.pos.length === 3) {
        const [x, y, z] = act.pos.map(Number);
        const goal = new goals.GoalNear(x, y, z, 1);
        await bot.pathfinder.goto(goal).catch(() => {});
      } else if (cmd === "look_at") {
        if (act.target && bots.has(act.target)) {
          const targetBot = bots.get(act.target);
          if (targetBot && targetBot.entity) {
            await bot.lookAt(targetBot.entity.position.offset(0, 1.6, 0));
          }
        } else if (Array.isArray(act.pos) && act.pos.length === 3) {
          await bot.lookAt(new Vec3(Number(act.pos[0]), Number(act.pos[1]), Number(act.pos[2])));
        }
      } else if (cmd === "swing") {
        bot.swingArm("right");
      } else if (cmd === "jump") {
        bot.setControlState("jump", true);
        await sleep(300);
        bot.setControlState("jump", false);
      } else if (cmd === "chat" && act.text) {
        bot.chat(String(act.text));
      } else if (cmd === "wait") {
        await sleep(Math.max(50, Math.round(Number(act.sec || 0.5) * 1000)));
      }

      console.log(`ACTION_DONE: ${i + 1}/${actions.length}`);
    }

    const elapsed = Date.now() - startTime;
    if (elapsed < durationMs) {
      await sleep(durationMs - elapsed);
    }

    console.log("RECORD_STOP");
  } finally {
    for (const bot of bots.values()) {
      try {
        bot.quit("MC-AutoStudio shot complete");
      } catch (_) {}
    }
  }
}

runDirector()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(`DIRECTOR_ERROR: ${err && err.stack ? err.stack : err}`);
    process.exit(1);
  });
